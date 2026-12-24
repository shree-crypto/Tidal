// SPDX-License-Identifier: AGPL-3.0-only
//! Experts on llama.cpp's own GPU code: the vendored ggml (vendor/ggml, MIT) with its Vulkan or
//! CUDA backend, driven through `csrc/ggml_gpu.c`. The graph is the one llama.cpp builds for MoE
//! layers (`mul_mat_id` over an expert bank, `swiglu`, `mul_mat_id`), so the GPU kernels are
//! llama.cpp's, not Tidal's.
//!
//! Tidal's nested planes convert exactly to ggml's Q4_1 blocks (see [`nested_to_q4_1`]), so the
//! GPU keeps a cache of converted experts (refined or base-only) in Q4_1. Experts that miss the
//! cache are converted and copied in on use, least recently used out, like llama.cpp's MoE cache
//! (`--moe-cache-mib`). Tested here on Mesa's software Vulkan driver; real-GPU speed unmeasured.

use crate::experts_gpu::{ExpertGpu, Job, Shape};
use crate::quant::{BASE_GROUP, G, LOW_GROUP};
use anyhow::{bail, ensure, Result};
use half::f16;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

extern "C" {
    fn tg_devices(out: *mut c_char, n: usize) -> i32;
    fn tg_open(hidden: i64, inter: i64, slots: i32, err: *mut c_char, n: usize) -> *mut c_void;
    fn tg_name(c: *const c_void) -> *const c_char;
    fn tg_upload(c: *mut c_void, slot: i32, gate: *const u8, up: *const u8, down: *const u8)
        -> i32;
    fn tg_moe(
        c: *mut c_void,
        x: *const f32,
        n_tokens: i32,
        ids: *const i32,
        w: *const f32,
        n_used: i32,
        out: *mut f32,
    ) -> i32;
    fn tg_sync(c: *mut c_void);
    fn tg_close(c: *mut c_void);
}

/// Q4_1 block: f16 scale, f16 min, 16 bytes of 4-bit codes (32 weights).
pub const Q4_1_BLOCK: usize = 20;

/// Q2_K block (256 weights): 16 sub-block bytes (4-bit scale, 4-bit min), 64 bytes of 2-bit
/// codes, f16 d, f16 dmin.
pub const Q2_K_BLOCK: usize = 84;

/// Convert base planes (`rows` x `cols`, `cols` a multiple of 256) to ggml Q2_K rows, so a
/// base-only expert takes 2.6 bits on the GPU, not Q4_1's 5. Each Q2_K block holds four base
/// groups: their codes stay as they are, their scales and minimums become 4-bit steps of the
/// block's d and dmin (about 6% of the weights' size added to the base's own error).
pub fn base_to_q2_k(base: &[u8], rows: usize, cols: usize, out: &mut [u8]) {
    debug_assert!(cols.is_multiple_of(256));
    let blocks = rows * cols / 256;
    debug_assert_eq!(out.len(), blocks * Q2_K_BLOCK);
    let code = |b: &[u8], i: usize| (b[4 + i % 16] >> (2 * (i / 16))) & 3;
    for k in 0..blocks {
        let gs: [&[u8]; 4] =
            std::array::from_fn(|j| &base[(4 * k + j) * BASE_GROUP..(4 * k + j + 1) * BASE_GROUP]);
        let f = |b: &[u8], o: usize| f16::from_le_bytes([b[o], b[o + 1]]).to_f32();
        // base: w = m + (4 c + 1.5) s, so per group step 4 s and value at code 0 m + 1.5 s
        let step: [f32; 4] = std::array::from_fn(|j| 4.0 * f(gs[j], 0));
        let neg: [f32; 4] = std::array::from_fn(|j| -(f(gs[j], 2) + 1.5 * f(gs[j], 0)));
        let o = &mut out[k * Q2_K_BLOCK..(k + 1) * Q2_K_BLOCK];
        let d = f16::from_f32(step.iter().fold(0f32, |a, &x| a.max(x)) / 15.0);
        let sign = if neg.iter().sum::<f32>() < 0.0 {
            -1.0
        } else {
            1.0
        };
        let dmin = f16::from_f32(sign * neg.iter().fold(0f32, |a, &x| a.max(x.abs())) / 15.0);
        let q4 = |x: f32, unit: f32| {
            if unit == 0.0 {
                0
            } else {
                (x / unit).round().clamp(0.0, 15.0) as u8
            }
        };
        for j in 0..4 {
            let b = q4(step[j], d.to_f32()) | (q4(neg[j], dmin.to_f32()) << 4);
            o[4 * j..4 * j + 4].fill(b);
        }
        // codes: ggml packs 4 weights 32 apart into each byte of a 128-weight half
        for half in 0..2 {
            for l in 0..32 {
                let mut b = 0u8;
                for s in 0..4 {
                    let i = half * 128 + 32 * s + l;
                    b |= code(gs[i / 64], i % 64) << (2 * s);
                }
                o[16 + half * 32 + l] = b;
            }
        }
        o[80..82].copy_from_slice(&d.to_le_bytes());
        o[82..84].copy_from_slice(&dmin.to_le_bytes());
    }
}

/// False on a Windows PC without a Vulkan driver. tidal.exe loads vulkan-1.dll on first use
/// (tidal-cli/build.rs), so ggml's Vulkan code would crash there instead of finding no GPU.
#[cfg(all(windows, feature = "vulkan"))]
fn driver_present() -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    }
    // SAFETY: the name is NUL-terminated; the library stays loaded for ggml to use
    !unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr()) }.is_null()
}

#[cfg(not(all(windows, feature = "vulkan")))]
fn driver_present() -> bool {
    true
}

/// GPUs ggml can use, one line each.
pub fn devices() -> Vec<String> {
    if !driver_present() {
        return Vec::new();
    }
    let mut buf = vec![0u8; 4096];
    // SAFETY: the buffer is writable for its length and tg_devices NUL-terminates within it
    let n = unsafe { tg_devices(buf.as_mut_ptr() as *mut c_char, buf.len()) };
    if n <= 0 {
        return Vec::new();
    }
    let s = CStr::from_bytes_until_nul(&buf).map(|c| c.to_string_lossy().into_owned());
    s.unwrap_or_default().lines().map(str::to_owned).collect()
}

/// Convert nested rows (`rows` x `cols`) to ggml Q4_1 rows. Refined (low given):
/// w = m + (4 hi + lo) s, which is Q4_1 with d = s, q = 4 hi + lo. Base only:
/// w = m + (4 hi + 1.5) s, which is Q4_1 with d = 4 s, min = m + 1.5 s, q = hi (min is rounded
/// to f16, the only change).
pub fn nested_to_q4_1(base: &[u8], low: Option<&[u8]>, rows: usize, cols: usize, out: &mut [u8]) {
    let groups = rows * cols / G;
    debug_assert_eq!(out.len(), groups * 2 * Q4_1_BLOCK);
    let code = |b: &[u8], i: usize| (b[i % 16] >> (2 * (i / 16))) & 3;
    for g in 0..groups {
        let b = &base[g * BASE_GROUP..(g + 1) * BASE_GROUP];
        let s = f16::from_le_bytes([b[0], b[1]]);
        let m = f16::from_le_bytes([b[2], b[3]]);
        let hi = &b[4..20];
        let lo = low.map(|l| &l[g * LOW_GROUP..(g + 1) * LOW_GROUP]);
        let (d, mn) = match lo {
            Some(_) => (s, m),
            None => (
                f16::from_f32(4.0 * s.to_f32()),
                f16::from_f32(m.to_f32() + 1.5 * s.to_f32()),
            ),
        };
        let q = |i: usize| match lo {
            Some(lo) => 4 * code(hi, i) + code(lo, i),
            None => code(hi, i),
        };
        for half in 0..2 {
            let o = &mut out[(2 * g + half) * Q4_1_BLOCK..(2 * g + half + 1) * Q4_1_BLOCK];
            o[0..2].copy_from_slice(&d.to_le_bytes());
            o[2..4].copy_from_slice(&mn.to_le_bytes());
            for j in 0..16 {
                o[4 + j] = q(32 * half + j) | (q(32 * half + j + 16) << 4);
            }
        }
    }
}

struct Cache {
    /// (layer * experts + expert, refined) -> (slot, last use)
    map: HashMap<(u32, bool), (usize, u64)>,
    free: Vec<usize>,
    clock: u64,
}

pub struct GgmlExperts {
    ctx: Mutex<*mut c_void>,
    cache: Mutex<Cache>,
    info: String,
    shape: Shape,
    slots: usize,
    uploads: AtomicU64,
}

// SAFETY: the ggml context is only used under the `ctx` mutex.
unsafe impl Send for GgmlExperts {}
unsafe impl Sync for GgmlExperts {}

impl GgmlExperts {
    /// Open the first GPU ggml finds and reserve `slots` expert slots (at least one layer's
    /// worth, so a layer never runs out).
    pub fn new(shape: Shape, slots: usize) -> Result<Self> {
        ensure!(
            driver_present(),
            "no Vulkan driver (vulkan-1.dll) on this PC"
        );
        let slots = slots.max(shape.experts);
        let mut err = vec![0u8; 512];
        // SAFETY: err is writable for its length
        let ctx = unsafe {
            tg_open(
                shape.hidden as i64,
                shape.inter as i64,
                slots as i32,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if ctx.is_null() {
            let m = CStr::from_bytes_until_nul(&err).map(|c| c.to_string_lossy().into_owned());
            bail!("{}", m.unwrap_or_default());
        }
        // SAFETY: ctx is valid and tg_name returns a NUL-terminated string it owns
        let name = unsafe { CStr::from_ptr(tg_name(ctx)) }
            .to_string_lossy()
            .into_owned();
        let slot_mb = 3 * shape.hidden * shape.inter / 32 * Q4_1_BLOCK;
        let info = format!(
            "{name} through llama.cpp's ggml, {} expert slots ({} MB)",
            slots,
            (slots * slot_mb) >> 20
        );
        Ok(Self {
            ctx: Mutex::new(ctx),
            cache: Mutex::new(Cache {
                map: HashMap::new(),
                free: (0..slots).rev().collect(),
                clock: 0,
            }),
            info,
            shape,
            slots,
            uploads: AtomicU64::new(0),
        })
    }

    /// Queue one expert's copy to `slot`. The returned buffers back the queued copy: keep them
    /// until the next `tg_moe` returns.
    fn upload(&self, ctx: *mut c_void, slot: usize, job: &Job) -> Result<[Vec<u8>; 3]> {
        let sh = &self.shape;
        let (h, inter) = (sh.hidden, sh.inter);
        let conv = |k: usize, rows: usize, cols: usize| {
            let nb = rows * cols / G * BASE_GROUP;
            let nl = rows * cols / G * LOW_GROUP;
            let b = &job.base[sh.eoff_base[k]..sh.eoff_base[k] + nb];
            let lo = job.low.map(|l| &l[sh.eoff_low[k]..sh.eoff_low[k] + nl]);
            let mut q = vec![0u8; rows * cols / 32 * Q4_1_BLOCK];
            nested_to_q4_1(b, lo, rows, cols, &mut q);
            q
        };
        let (g, u, d) = (conv(0, inter, h), conv(1, inter, h), conv(2, h, inter));
        // SAFETY: each buffer holds one full matrix of the bank's shape
        let rc = unsafe { tg_upload(ctx, slot as i32, g.as_ptr(), u.as_ptr(), d.as_ptr()) };
        ensure!(rc == 0, "GPU upload failed ({rc})");
        self.uploads.fetch_add(1, Relaxed);
        Ok([g, u, d])
    }
}

impl ExpertGpu for GgmlExperts {
    fn info(&self) -> &str {
        &self.info
    }

    fn uploads(&self) -> u64 {
        self.uploads.load(Relaxed)
    }

    fn run_layer(&self, l: usize, jobs: &[Job], x: &[f32]) -> Result<Vec<f32>> {
        let h = self.shape.hidden;
        let total: usize = jobs.iter().map(|j| j.tokens).sum();
        ensure!(x.len() == total * h, "input rows do not match the jobs");
        ensure!(
            jobs.len() <= self.slots,
            "more experts in one layer than GPU slots"
        );
        if total == 0 {
            return Ok(Vec::new());
        }
        let ctx = self.ctx.lock();
        let mut c = self.cache.lock();
        c.clock += 1;
        let now = c.clock;
        let mut ids = Vec::with_capacity(total);
        let mut queued = Vec::new(); // host copies of queued uploads, read until tg_moe returns
        for j in jobs {
            let key = ((l * self.shape.experts + j.expert) as u32, j.low.is_some());
            let slot = match c.map.get_mut(&key) {
                Some(e) => {
                    e.1 = now;
                    e.0
                }
                None => {
                    let s = match c.free.pop() {
                        Some(s) => s,
                        None => {
                            // least recently used slot that this layer call does not use
                            let (&k, &(s, _)) = c
                                .map
                                .iter()
                                .filter(|(_, v)| v.1 != now)
                                .min_by_key(|(_, v)| v.1)
                                .expect("slots >= experts per call");
                            c.map.remove(&k);
                            s
                        }
                    };
                    match self.upload(*ctx, s, j) {
                        Ok(b) => queued.push(b),
                        Err(e) => {
                            unsafe { tg_sync(*ctx) }; // finish queued copies before their buffers go
                            return Err(e);
                        }
                    }
                    c.map.insert(key, (s, now));
                    s
                }
            };
            ids.extend(std::iter::repeat_n(slot as i32, j.tokens));
        }
        drop(c);
        let w = vec![1f32; total];
        let mut y = vec![0f32; total * h];
        // SAFETY: x is [total, h], ids and w are [total], y is [total, h]
        let rc = unsafe {
            tg_moe(
                *ctx,
                x.as_ptr(),
                total as i32,
                ids.as_ptr(),
                w.as_ptr(),
                1,
                y.as_mut_ptr(),
            )
        };
        drop(queued);
        ensure!(rc == 0, "GPU compute failed ({rc})");
        Ok(y)
    }
}

impl Drop for GgmlExperts {
    fn drop(&mut self) {
        // SAFETY: the context was opened by tg_open and is closed once
        unsafe { tg_close(*self.ctx.get_mut()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequant_row_nested, quantize_matrix_nested};

    fn dequant_q4_1(q: &[u8], n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        for b in 0..n / 32 {
            let o = &q[b * Q4_1_BLOCK..];
            let d = f16::from_le_bytes([o[0], o[1]]).to_f32();
            let m = f16::from_le_bytes([o[2], o[3]]).to_f32();
            for j in 0..16 {
                v[b * 32 + j] = m + d * (o[4 + j] & 15) as f32;
                v[b * 32 + j + 16] = m + d * (o[4 + j] >> 4) as f32;
            }
        }
        v
    }

    fn dequant_q2_k(q: &[u8], n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        for b in 0..n / 256 {
            let o = &q[b * Q2_K_BLOCK..(b + 1) * Q2_K_BLOCK];
            let (sc, qs) = (&o[0..16], &o[16..80]);
            let d = f16::from_le_bytes([o[80], o[81]]).to_f32();
            let dmin = f16::from_le_bytes([o[82], o[83]]).to_f32();
            for i in 0..256 {
                let (half, rest) = (i / 128, i % 128);
                let code = (qs[half * 32 + rest % 32] >> (2 * (rest / 32))) & 3;
                let s = sc[i / 16];
                v[b * 256 + i] = d * (s & 15) as f32 * code as f32 - dmin * (s >> 4) as f32;
            }
        }
        v
    }

    #[test]
    fn base_converts_to_q2_k() {
        let (rows, cols) = (4, 512);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01 * (1.0 + (i / 64 % 3) as f32))
            .collect();
        let (b, _) = quantize_matrix_nested(&w, rows, cols);
        let mut q = vec![0u8; rows * cols / 256 * Q2_K_BLOCK];
        base_to_q2_k(&b, rows, cols, &mut q);
        let got = dequant_q2_k(&q, rows * cols);
        let mut want = vec![0f32; rows * cols];
        let bb = cols / G * BASE_GROUP;
        for r in 0..rows {
            dequant_row_nested(
                &b[r * bb..(r + 1) * bb],
                None,
                &mut want[r * cols..(r + 1) * cols],
            );
        }
        let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
        let err: Vec<f32> = want.iter().zip(&got).map(|(a, g)| a - g).collect();
        // the 4-bit sub-block scales and mins of Q2_K add a little to the base's own error
        assert!(
            rms(&err) < 0.08 * rms(&want),
            "error {} of {}",
            rms(&err),
            rms(&want)
        );
    }

    #[test]
    fn nested_converts_to_q4_1() {
        let (rows, cols) = (4, 128);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
            .collect();
        let (b, lo) = quantize_matrix_nested(&w, rows, cols);
        let mut q = vec![0u8; rows * cols / 32 * Q4_1_BLOCK];
        for refined in [true, false] {
            nested_to_q4_1(&b, refined.then_some(&lo[..]), rows, cols, &mut q);
            let got = dequant_q4_1(&q, rows * cols);
            let mut want = vec![0f32; cols];
            for r in 0..rows {
                let (bb, lb) = (cols / G * BASE_GROUP, cols / G * LOW_GROUP);
                let l = refined.then(|| &lo[r * lb..(r + 1) * lb]);
                dequant_row_nested(&b[r * bb..(r + 1) * bb], l, &mut want);
                for (i, (a, g)) in want.iter().zip(&got[r * cols..]).enumerate() {
                    let tol = if refined {
                        1e-6
                    } else {
                        2e-3 * (1.0 + a.abs())
                    };
                    assert!(
                        (a - g).abs() <= tol,
                        "refined {refined}, row {r}, {i}: {a} vs {g}"
                    );
                }
            }
        }
    }
}
