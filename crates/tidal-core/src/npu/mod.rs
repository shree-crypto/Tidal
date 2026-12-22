// SPDX-License-Identifier: AGPL-3.0-only
//! Prompt reading on the NPU of AMD Ryzen AI chips (XDNA 2): in each layer of a prefill pass the
//! experts with the most tokens run on the NPU while the CPU runs the others. Off by default
//! (`--npu on`).
//!
//! The NPU runs a program from FastFlowLM (vendor/fastflowlm, MIT) that multiplies by 4-bit
//! weights directly; [`layout`] converts Tidal's nested planes to its format and [`txn`] writes
//! its instructions. AMD's runtime (XRT) comes with the NPU driver and is loaded on first use
//! ([`xrt`], Windows). [`soft`] does the same arithmetic on the CPU, for tests and for measuring
//! what the NPU's rounding costs.
//!
//! The kernel always works on 512 rows, so an expert with few tokens costs the NPU as much as
//! one with many. That is why the split goes by tokens, as in KTransformers and Fiddler, which
//! give the busiest experts to a GPU; here the cut moves with the measured speed of both sides.

pub mod layout;
pub mod soft;
pub mod txn;
#[cfg(windows)]
pub mod xrt;

use crate::experts_gpu::Shape;
use anyhow::{ensure, Result};
use layout::{w_bytes, x_bytes, STEP};
use parking_lot::Mutex;
use rayon::prelude::*;
use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Duration;

/// `Y[rows, out] = act(X[rows, in] W[out, in]^T)`; `W` starts `w_at` bytes into its buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Call {
    pub rows: usize,
    pub cols_in: usize,
    pub cols_out: usize,
    pub w_at: usize,
    pub silu: bool,
}

/// Memory both the CPU and the device can use.
pub struct Buf {
    ptr: *mut u8,
    len: usize,
    /// what keeps `ptr` alive
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) owner: Box<dyn Any + Send + Sync>,
}
// SAFETY: `ptr` points to `len` bytes owned by `owner`; access follows Rust's borrows of `Buf`.
unsafe impl Send for Buf {}
// SAFETY: as above.
unsafe impl Sync for Buf {}

impl Buf {
    /// # Safety
    /// `ptr` must be valid for reads and writes of `len` bytes for as long as `owner` lives.
    pub(crate) unsafe fn new(ptr: *mut u8, len: usize, owner: Box<dyn Any + Send + Sync>) -> Self {
        Self { ptr, len, owner }
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: see `new`
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: see `new`
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Something that runs [`Call`]s: the NPU, or its emulation.
pub trait Device: Send + Sync {
    fn info(&self) -> &str;
    fn buf(&self, bytes: usize) -> Result<Buf>;
    /// Make what the CPU wrote to `b` visible to the device.
    fn flush(&self, b: &Buf) -> Result<()>;
    /// Run one call and wait for it; `y` is then readable by the CPU.
    fn run(&self, call: Call, y: &mut Buf, x: &Buf, w: &Buf) -> Result<()>;
    /// Whether its speed says anything about the NPU's.
    fn timed(&self) -> bool {
        true
    }
}

/// The NPU of this PC.
#[cfg(windows)]
pub fn open() -> Result<Arc<dyn Device>> {
    Ok(Arc::new(xrt::Npu::open()?))
}
#[cfg(not(windows))]
pub fn open() -> Result<Arc<dyn Device>> {
    anyhow::bail!("the NPU is supported on Windows only so far")
}

/// One expert's tokens in a layer: which rows of the layer's input it reads.
pub struct Job<'a> {
    pub expert: usize,
    pub rows: &'a [usize],
}

/// Buffers of one stream of work. Two streams keep the NPU busy while the CPU prepares the next
/// expert's input.
struct Lane {
    x: Buf,
    gate: Buf,
    up: Buf,
    a: Buf,
    y: Buf,
}
const LANES: usize = 2;

/// Measured cost: NPU seconds per expert and 512 rows, CPU seconds per expert row.
struct Pace {
    npu: f64,
    cpu: f64,
}

pub struct Experts {
    dev: Arc<dyn Device>,
    shape: Shape,
    /// experts kept in the device's format, at most `per_layer` in each layer
    held: Mutex<HashMap<(usize, usize), Arc<Buf>>>,
    per_layer: usize,
    lanes: Vec<Mutex<Option<Lane>>>,
    pace: Mutex<Pace>,
    /// set after a failure: the CPU then does everything
    failed: AtomicBool,
    pub rows_npu: AtomicUsize,
    pub rows_cpu: AtomicUsize,
}

impl Experts {
    /// Keep up to `bytes` of experts in the device's format.
    pub fn new(dev: Arc<dyn Device>, shape: Shape, bytes: usize) -> Result<Self> {
        let (h, i) = (shape.hidden, shape.inter);
        ensure!(
            h.is_multiple_of(STEP) && i.is_multiple_of(STEP),
            "the NPU program needs expert sizes that are multiples of {STEP}, this model has {h} x {i}"
        );
        let per_layer = (bytes / (3 * w_bytes(h, i)) / shape.layers).min(shape.experts);
        ensure!(
            per_layer > 0,
            "too little memory for one expert per layer on the NPU"
        );
        Ok(Self {
            dev,
            shape,
            held: Mutex::default(),
            per_layer,
            lanes: (0..LANES).map(|_| Mutex::new(None)).collect(),
            // first guesses for a 4-core laptop; both move to what is measured
            pace: Mutex::new(Pace {
                npu: 7e-4,
                cpu: 4e-5,
            }),
            failed: AtomicBool::new(false),
            rows_npu: AtomicUsize::new(0),
            rows_cpu: AtomicUsize::new(0),
        })
    }

    pub fn info(&self) -> String {
        format!(
            "{}, up to {} of {} experts per layer",
            self.dev.info(),
            self.per_layer,
            self.shape.experts
        )
    }

    /// Whether every expert of the model fits.
    pub fn holds_all(&self) -> bool {
        self.per_layer == self.shape.experts
    }

    /// How many more experts of layer `l` fit.
    pub fn room(&self, l: usize) -> usize {
        let held = self.held.lock();
        self.per_layer - held.keys().filter(|k| k.0 == l).count()
    }

    pub fn has(&self, l: usize, e: usize) -> bool {
        self.held.lock().contains_key(&(l, e))
    }

    /// Copy an expert (nested planes, row by row) to the device's format.
    pub fn load(&self, l: usize, e: usize, base: &[u8], low: Option<&[u8]>) -> Result<()> {
        let sh = &self.shape;
        let (h, inter) = (sh.hidden, sh.inter);
        let n = w_bytes(h, inter);
        let mut b = self.dev.buf(3 * n)?;
        for (k, out) in b.bytes_mut().chunks_exact_mut(n).enumerate() {
            let (rows, cols) = if k == 2 { (h, inter) } else { (inter, h) };
            layout::pack_w(
                &base[sh.eoff_base[k]..],
                low.map(|b| &b[sh.eoff_low[k]..]),
                rows,
                cols,
                out,
            );
        }
        self.dev.flush(&b)?;
        self.held.lock().insert((l, e), Arc::new(b));
        Ok(())
    }

    /// How many experts, given their token counts in falling order, the NPU should take so that
    /// both sides finish at about the same time. The CPU also has `others` tokens to run.
    pub fn split(&self, tokens: &[usize], others: usize) -> usize {
        let p = self.pace.lock();
        let mut cpu = (others + tokens.iter().sum::<usize>()) as f64 * p.cpu;
        let (mut npu, mut best) = (0.0, (cpu, 0));
        for (k, t) in tokens.iter().enumerate() {
            npu += t.div_ceil(STEP) as f64 * p.npu;
            cpu -= *t as f64 * p.cpu;
            if npu.max(cpu) < best.0 {
                best = (npu.max(cpu), k + 1);
            }
        }
        best.1
    }

    /// The CPU ran `rows` expert rows in `t`.
    pub fn cpu_took(&self, rows: usize, t: Duration) {
        self.rows_cpu.fetch_add(rows, Relaxed);
        // a few rows say little about the pace
        if rows >= 64 && self.dev.timed() {
            let p = &mut self.pace.lock().cpu;
            *p += (t.as_secs_f64() / rows as f64 - *p) * 0.2;
        }
    }

    /// Stop using the NPU.
    pub fn give_up(&self) {
        self.failed.store(true, Relaxed);
    }

    /// Whether a failure stopped the NPU.
    pub fn stopped(&self) -> bool {
        self.failed.load(Relaxed)
    }

    /// Run loaded experts of layer `l`. Returns each job's output rows, `[job.rows, hidden]`.
    pub fn run(&self, l: usize, jobs: &[Job], x: &[f32]) -> Result<Vec<Vec<f32>>> {
        let t = std::time::Instant::now();
        let next = AtomicUsize::new(0);
        let out: Vec<Mutex<Vec<f32>>> = jobs.iter().map(|_| Mutex::default()).collect();
        std::thread::scope(|s| {
            let lanes: Vec<_> = self.lanes[..jobs.len().min(LANES)]
                .iter()
                .map(|lane| {
                    s.spawn(|| -> Result<()> {
                        let mut lane = lane.lock();
                        if lane.is_none() {
                            *lane = Some(self.new_lane()?);
                        }
                        let lane = lane.as_mut().unwrap();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            let Some(j) = jobs.get(i) else { break };
                            *out[i].lock() = self.expert(l, j, x, lane)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            lanes
                .into_iter()
                .try_for_each(|t| t.join().expect("NPU thread panicked"))
        })?;
        let rows: usize = jobs.iter().map(|j| j.rows.len()).sum();
        let steps: usize = jobs.iter().map(|j| j.rows.len().div_ceil(STEP)).sum();
        self.rows_npu.fetch_add(rows, Relaxed);
        if self.dev.timed() {
            let p = &mut self.pace.lock().npu;
            *p += (t.elapsed().as_secs_f64() / steps.max(1) as f64 - *p) * 0.2;
        }
        Ok(out.into_iter().map(Mutex::into_inner).collect())
    }

    fn new_lane(&self) -> Result<Lane> {
        let (h, i) = (self.shape.hidden, self.shape.inter);
        let zeroed = |n: usize| -> Result<Buf> {
            let mut b = self.dev.buf(n)?;
            b.bytes_mut().fill(0);
            Ok(b)
        };
        Ok(Lane {
            x: zeroed(x_bytes(STEP, h))?,
            gate: zeroed(2 * STEP * i)?,
            up: zeroed(2 * STEP * i)?,
            a: zeroed(x_bytes(STEP, i))?,
            y: zeroed(2 * STEP * h)?,
        })
    }

    /// down(SiLU(gate x) * up x) for one expert, 512 rows at a time.
    fn expert(&self, l: usize, job: &Job, x: &[f32], b: &mut Lane) -> Result<Vec<f32>> {
        let (h, inter) = (self.shape.hidden, self.shape.inter);
        let w = self.held.lock().get(&(l, job.expert)).cloned();
        let w = w.ok_or_else(|| anyhow::anyhow!("expert {} is not on the NPU", job.expert))?;
        let n = w_bytes(h, inter);
        let call = |k: usize| Call {
            rows: STEP,
            cols_in: if k == 2 { inter } else { h },
            cols_out: if k == 2 { h } else { inter },
            w_at: k * n,
            silu: k == 0,
        };
        let mut out = vec![0f32; job.rows.len() * h];
        let (mut g, mut u) = (vec![0f32; inter], vec![0f32; inter]);
        for (rows, out) in job.rows.chunks(STEP).zip(out.chunks_mut(STEP * h)) {
            // rows past the last token only pad the NPU's 512; their results are not read
            for (i, r) in rows.iter().enumerate() {
                layout::pack_x_row(&x[r * h..(r + 1) * h], i, b.x.bytes_mut());
            }
            self.dev.flush(&b.x)?;
            self.dev.run(call(0), &mut b.gate, &b.x, &w)?;
            self.dev.run(call(1), &mut b.up, &b.x, &w)?;
            for i in 0..rows.len() {
                layout::read_y_row(b.gate.bytes(), i, &mut g);
                layout::read_y_row(b.up.bytes(), i, &mut u);
                g.iter_mut().zip(&u).for_each(|(g, u)| *g *= u);
                layout::pack_x_row(&g, i, b.a.bytes_mut());
            }
            self.dev.flush(&b.a)?;
            self.dev.run(call(2), &mut b.y, &b.a, &w)?;
            for (i, o) in out.chunks_exact_mut(h).enumerate() {
                layout::read_y_row(b.y.bytes(), i, o);
            }
        }
        Ok(out)
    }

    /// Load every expert, `planes` giving its base and low planes.
    pub fn load_all(
        &self,
        planes: impl Fn(usize, usize) -> (Vec<u8>, Option<Vec<u8>>) + Sync,
    ) -> Result<()> {
        let n = self.shape.experts;
        (0..self.shape.layers * n)
            .into_par_iter()
            .try_for_each(|k| {
                let (base, low) = planes(k / n, k % n);
                self.load(k / n, k % n, &base, low.as_deref())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_balances_measured_speeds() {
        let shape = Shape {
            layers: 1,
            experts: 64,
            hidden: 512,
            inter: 512,
            base_rec: 0,
            low_payload: 0,
            eoff_base: [0; 3],
            eoff_low: [0; 3],
        };
        let x = Experts::new(Arc::new(soft::Soft), shape, 1 << 30).unwrap();
        assert!(x.holds_all());
        // one token each: the NPU's 512 rows are wasted
        assert_eq!(x.split(&[1; 8], 0), 0);
        // 0.7 ms per NPU expert, 0.04 ms per CPU row: 3 x 0.7 ms against 40 rows
        assert_eq!(x.split(&[300, 200, 100, 20, 10, 10], 0), 3);
        // a CPU ten times faster keeps more
        x.pace.lock().cpu = 4e-6;
        assert!(x.split(&[300, 200, 100, 20, 10, 10], 0) < 3);
        assert_eq!(x.split(&[], 0), 0);
    }

    /// Experts through every conversion, the instructions' buffers and the NPU's rounding,
    /// against plain f32 arithmetic on the stored weights.
    #[test]
    fn experts_match_plain_arithmetic() {
        use crate::quant::{base_bytes, dequant_row_nested, low_bytes, quantize_matrix_nested};
        let (h, inter) = (1024usize, 512usize);
        let mut s = 9u64;
        let mut noise = |n: usize, k: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * k
                })
                .collect()
        };
        let (mut base, mut low, mut mats) = (Vec::new(), Vec::new(), Vec::new());
        for (r, c) in [(inter, h), (inter, h), (h, inter)] {
            let (b, l) = quantize_matrix_nested(&noise(r * c, 0.1), r, c);
            let mut w = vec![0f32; r * c];
            for (i, w) in w.chunks_exact_mut(c).enumerate() {
                let (nb, nl) = (base_bytes(1, c), low_bytes(1, c));
                dequant_row_nested(&b[i * nb..(i + 1) * nb], Some(&l[i * nl..(i + 1) * nl]), w);
            }
            base.extend(b);
            low.extend(l);
            mats.push(w);
        }
        let shape = Shape {
            layers: 2,
            experts: 2,
            hidden: h,
            inter,
            base_rec: base.len(),
            low_payload: low.len(),
            eoff_base: [0, base_bytes(inter, h), 2 * base_bytes(inter, h)],
            eoff_low: [0, low_bytes(inter, h), 2 * low_bytes(inter, h)],
        };
        let npu = Experts::new(Arc::new(soft::Soft), shape, 1 << 30).unwrap();
        npu.load(1, 0, &base, Some(&low)).unwrap();
        assert_eq!((npu.room(0), npu.room(1)), (2, 1));

        let x = noise(700 * h, 1.0);
        // more than one call's worth, not in order
        let rows: Vec<usize> = (0..600).map(|i| (i * 7 + 3) % 700).collect();
        let job = Job {
            expert: 0,
            rows: &rows,
        };
        let got = npu.run(1, &[job], &x).unwrap().pop().unwrap();
        let mul = |w: &[f32], x: &[f32]| -> Vec<f32> {
            w.chunks_exact(x.len())
                .map(|w| w.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        for (r, got) in rows.iter().zip(got.chunks_exact(h)).step_by(37) {
            let x = &x[r * h..(r + 1) * h];
            let a: Vec<f32> = mul(&mats[0], x)
                .iter()
                .zip(mul(&mats[1], x))
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let want = mul(&mats[2], &a);
            let d: f32 = want.iter().zip(got).map(|(a, b)| (a - b).powi(2)).sum();
            let n: f32 = want.iter().map(|a| a * a).sum();
            assert!((d / n).sqrt() < 0.05, "row {r}: off by {}", (d / n).sqrt());
        }
    }
}
