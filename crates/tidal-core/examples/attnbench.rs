// SPDX-License-Identifier: AGPL-3.0-only
//! Attention microbenchmark: one decode query over n cached positions (OLMoE shape: 16 heads,
//! head_dim 128, no grouping), F32, Q4 and K8V4 KV. Prints time per call and the peak heap that a call
//! allocates on top of the cache (score buffers and scratch), counted by a wrapping allocator.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};
use std::time::Instant;
use tidal_core::kv::{KvCache, KvMode};

struct Counting;
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let n = LIVE.fetch_add(l.size() as isize, Relaxed) + l.size() as isize;
        PEAK.fetch_max(n, Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as isize, Relaxed);
        System.dealloc(p, l)
    }
}
#[global_allocator]
static A: Counting = Counting;

fn main() {
    let (heads, hd) = (16usize, 128usize);
    let kvd = heads * hd;
    let mut s = 7u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    };
    let q: Vec<f32> = (0..heads * hd).map(|_| rnd()).collect();
    let mut out = vec![0f32; heads * hd];
    for mode in [KvMode::F32, KvMode::Q4, KvMode::K8V4] {
        for n in [4096usize, 32768] {
            let mut c = KvCache::new(mode, 1, kvd, hd);
            let (mut k, mut v) = (vec![0f32; kvd], vec![0f32; kvd]);
            for _ in 0..n {
                k.iter_mut().for_each(|x| *x = rnd());
                v.iter_mut().for_each(|x| *x = rnd());
                c.push(0, &k, &v);
            }
            c.attend(0, &q, heads, n, &mut out); // warm up the thread pool
            let iters = if n > 8192 { 20 } else { 100 };
            let base = LIVE.load(Relaxed);
            PEAK.store(base, Relaxed);
            let t = Instant::now();
            for _ in 0..iters {
                c.attend(0, &q, heads, n, &mut out);
            }
            let dt = t.elapsed().as_secs_f64() / iters as f64;
            println!(
                "{mode:?} n={n}: {:.3} ms/call, peak scratch {:.1} KiB",
                dt * 1e3,
                (PEAK.load(Relaxed) - base) as f64 / 1024.0
            );
        }
    }
}
