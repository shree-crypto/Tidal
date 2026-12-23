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
use rayon::prelude::*;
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
    fn tg_close(c: *mut c_void);
}

/// Q4_1 block: f16 scale, f16 min, 16 bytes of 4-bit codes (32 weights).
pub const Q4_1_BLOCK: usize = 20;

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
        // Byte j holds codes j, j+16, j+32, j+48; a Q4_1 block's byte j holds codes j and j+16, so
        // each output byte needs one byte of each plane and the loop vectorizes.
        let hi: &[u8; 16] = hi.try_into().unwrap();
        let lo: Option<&[u8; 16]> = lo.map(|l| l.try_into().unwrap());
        for half in 0..2 {
            let o = &mut out[(2 * g + half) * Q4_1_BLOCK..(2 * g + half + 1) * Q4_1_BLOCK];
            o[0..2].copy_from_slice(&d.to_le_bytes());
            o[2..4].copy_from_slice(&mn.to_le_bytes());
            let q: &mut [u8; 16] = (&mut o[4..20]).try_into().unwrap();
            // the pair of 2-bit codes in a nibble, spread to the bottom of each output nibble
            let spread = |b: u8| {
                let n = b >> (4 * half);
                (n & 3) | ((n & 12) << 2)
            };
            match lo {
                Some(lo) => {
                    for j in 0..16 {
                        q[j] = (spread(hi[j]) << 2) | spread(lo[j]);
                    }
                }
                None => {
                    for j in 0..16 {
                        q[j] = spread(hi[j]);
                    }
                }
            }
        }
    }
}

struct Cache {
    /// (layer * experts + expert, refined) -> (slot, last use)
    map: HashMap<(u32, bool), (usize, u64)>,
    free: Vec<usize>,
    clock: u64,
    /// buffers of finished uploads, reused
    spare: Vec<Vec<u8>>,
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
                spare: Vec::new(),
            }),
            info,
            shape,
            slots,
            uploads: AtomicU64::new(0),
        })
    }

    /// One expert's gate, up and down as Q4_1, back to back.
    fn convert(&self, job: &Job, out: &mut Vec<u8>) {
        let sh = &self.shape;
        let (h, inter) = (sh.hidden, sh.inter);
        let q = h * inter / 32 * Q4_1_BLOCK;
        out.resize(3 * q, 0);
        let (nb, nl) = (h * inter / G * BASE_GROUP, h * inter / G * LOW_GROUP);
        for (k, o) in out.chunks_exact_mut(q).enumerate() {
            let b = &job.base[sh.eoff_base[k]..sh.eoff_base[k] + nb];
            let lo = job.low.map(|l| &l[sh.eoff_low[k]..sh.eoff_low[k] + nl]);
            let (rows, cols) = if k == 2 { (h, inter) } else { (inter, h) };
            nested_to_q4_1(b, lo, rows, cols, o);
        }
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
        let mut miss: Vec<(usize, &Job, Vec<u8>)> = Vec::new();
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
                    let buf = c.spare.pop().unwrap_or_default();
                    miss.push((s, j, buf));
                    c.map.insert(key, (s, now));
                    s
                }
            };
            ids.extend(std::iter::repeat_n(slot as i32, j.tokens));
        }
        miss.par_iter_mut().for_each(|(_, j, b)| self.convert(j, b));
        for (s, _, b) in &miss {
            let q = b.len() / 3;
            // SAFETY: b holds the slot's three matrices, q bytes each, and outlives tg_moe below
            let rc = unsafe {
                tg_upload(
                    *ctx,
                    *s as i32,
                    b.as_ptr(),
                    b[q..].as_ptr(),
                    b[2 * q..].as_ptr(),
                )
            };
            assert_eq!(rc, 0, "slot out of range");
        }
        self.uploads.fetch_add(miss.len() as u64, Relaxed);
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
        c.spare.extend(miss.into_iter().map(|m| m.2));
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
