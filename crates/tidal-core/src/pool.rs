// SPDX-License-Identifier: AGPL-3.0-only
//! A small persistent thread pool for the forward pass.
//!
//! One token runs a few parallel regions per layer, each tens of microseconds long. Waking
//! sleeping threads for each one costs about as much as the work, so, like ggml's thread pool,
//! the workers stay awake between regions: they spin for a short while after a region ends and
//! only then go to sleep. The calling thread always takes part.
//!
//! A region ends when its chunks are done, not when every worker has looked at it: a worker whose
//! core another program took (up to 15 ms on Windows, longer than a whole layer) misses the
//! region, and the threads still running do its share. Threads that wait yield every few
//! microseconds, so with more threads than free cores the one everybody waits for gets a core.
//!
//! The pool has as many threads as rayon's global pool (`--threads`), read on first use.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// How long an idle worker spins before it sleeps. Longer than the serial gaps inside a token,
/// short enough that an idle engine uses no CPU.
const SPIN: Duration = Duration::from_micros(200);

/// The region being run: a type-erased `Fn(usize)` and its number of chunks.
#[derive(Clone, Copy)]
struct Region {
    data: *const (),
    call: unsafe fn(*const (), usize),
    chunks: usize,
}

struct Shared {
    /// Written only by the owner of `busy` while the region is closed.
    region: std::cell::UnsafeCell<Region>,
    /// Bumped once per region; workers wait for it to change.
    epoch: AtomicU64,
    next: AtomicUsize,
    /// Workers may enter the current region.
    open: AtomicBool,
    /// Workers that entered; the region's closure outlives them.
    inside: AtomicUsize,
    /// Workers asleep, or about to be.
    sleeping: AtomicUsize,
    panicked: AtomicBool,
    lock: std::sync::Mutex<()>,
    wake: std::sync::Condvar,
}
// SAFETY: `region` is written only while `open` is false and published by setting it. A worker
// reads it only after counting itself in `inside` and then seeing `open`, and `run` closes the
// region and waits for `inside` to drop to 0 before it returns.
unsafe impl Sync for Shared {}
// SAFETY: as above; the raw pointer inside is only used while `Pool::run` keeps it alive.
unsafe impl Send for Shared {}

/// See the module documentation.
pub struct Pool {
    shared: &'static Shared,
    /// One region at a time; a second caller runs its region inline.
    busy: AtomicBool,
    workers: usize,
}

thread_local!(static INSIDE: Cell<bool> = const { Cell::new(false) });

/// The process-wide pool.
pub fn pool() -> &'static Pool {
    static P: OnceLock<Pool> = OnceLock::new();
    P.get_or_init(|| Pool::new(rayon::current_num_threads()))
}

unsafe fn nothing(_: *const (), _: usize) {}

impl Pool {
    fn new(threads: usize) -> Self {
        // the workers live as long as the process, so the state they share does too
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            region: std::cell::UnsafeCell::new(Region {
                data: std::ptr::null(),
                call: nothing,
                chunks: 0,
            }),
            epoch: AtomicU64::new(0),
            next: AtomicUsize::new(0),
            open: AtomicBool::new(false),
            inside: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            lock: std::sync::Mutex::new(()),
            wake: std::sync::Condvar::new(),
        }));
        let mut workers = 0;
        for i in 1..threads {
            let ok = std::thread::Builder::new()
                .name(format!("tidal-{i}"))
                .spawn(move || worker(shared))
                .is_ok();
            workers += ok as usize;
        }
        Self {
            shared,
            busy: AtomicBool::new(false),
            workers,
        }
    }

    /// Threads that take part in a region, the caller included.
    pub fn threads(&self) -> usize {
        self.workers + 1
    }

    /// Call `f(0)`, ..., `f(chunks - 1)`, each once, spread over the pool, and return when all
    /// are done. Runs inline when there is one chunk, when called from inside a region, or when
    /// another thread is using the pool.
    pub fn run<F: Fn(usize) + Sync>(&self, chunks: usize, f: F) {
        if chunks <= 1 || self.workers == 0 || INSIDE.get() || self.busy.swap(true, Acquire) {
            (0..chunks).for_each(f);
            return;
        }
        unsafe fn call<F: Fn(usize)>(p: *const (), i: usize) {
            // SAFETY: `p` is the `&f` below, alive until `run` returns.
            unsafe { (*(p as *const F))(i) }
        }
        let s = self.shared;
        let region = Region {
            data: &f as *const F as *const (),
            call: call::<F>,
            chunks,
        };
        // SAFETY: `busy` is ours and the region is closed: no worker reads it (see `Shared`).
        unsafe { *s.region.get() = region };
        s.next.store(0, Relaxed);
        s.open.store(true, SeqCst);
        s.epoch.fetch_add(1, SeqCst);
        if s.sleeping.load(SeqCst) > 0 {
            // taking the lock orders this against a worker between its last check and its wait
            drop(s.lock.lock().unwrap());
            s.wake.notify_all();
        }
        INSIDE.set(true);
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(s, region)));
        INSIDE.set(false);
        if mine.is_err() {
            // take the remaining chunks away from the workers
            s.next.store(chunks, Relaxed);
        }
        s.open.store(false, SeqCst);
        let mut n = 0u32;
        while s.inside.load(SeqCst) > 0 {
            // a worker may have lost its core to another program: let it run
            n += 1;
            if n.is_multiple_of(1 << 6) {
                std::thread::yield_now();
            }
            std::hint::spin_loop();
        }
        let bad = s.panicked.swap(false, Relaxed);
        self.busy.store(false, Release);
        match mine {
            Err(e) => std::panic::resume_unwind(e),
            Ok(()) => assert!(!bad, "a worker thread panicked"),
        }
    }
}

fn work(s: &Shared, r: Region) {
    loop {
        let i = s.next.fetch_add(1, Relaxed);
        if i >= r.chunks {
            return;
        }
        // SAFETY: `run` keeps the closure alive until every worker inside has left.
        unsafe { (r.call)(r.data, i) }
    }
}

fn worker(s: &'static Shared) {
    INSIDE.set(true);
    let mut seen = 0u64;
    loop {
        let mut n = 0u32;
        let mut since = None;
        loop {
            let e = s.epoch.load(Acquire);
            if e != seen {
                seen = e;
                break;
            }
            std::hint::spin_loop();
            n += 1;
            if !n.is_multiple_of(256) {
                continue;
            }
            if since.get_or_insert_with(Instant::now).elapsed() < SPIN {
                std::thread::yield_now();
                continue;
            }
            s.sleeping.fetch_add(1, SeqCst);
            let mut g = s.lock.lock().unwrap();
            while s.epoch.load(SeqCst) == seen {
                g = s.wake.wait(g).unwrap();
            }
            drop(g);
            s.sleeping.fetch_sub(1, SeqCst);
        }
        s.inside.fetch_add(1, SeqCst);
        if s.open.load(SeqCst) {
            // SAFETY: counted in `inside` before seeing `open`, so `run` waits for this worker
            // and the region is not rewritten until it leaves.
            let r = unsafe { *s.region.get() };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(s, r))).is_err() {
                s.panicked.store(true, Relaxed);
                s.next.store(r.chunks, Relaxed);
            }
        }
        s.inside.fetch_sub(1, SeqCst);
    }
}

/// `f(i, chunk)` for every `size`-long chunk of `v` (the last may be shorter), over the pool.
pub(crate) fn for_chunks<T: Send>(v: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let len = v.len();
    let p = SendPtr(v.as_mut_ptr());
    pool().run(len.div_ceil(size), |i| {
        let at = i * size;
        // SAFETY: chunk `i` of `v`, in bounds and disjoint from every other chunk.
        f(i, unsafe {
            std::slice::from_raw_parts_mut(p.at(at), size.min(len - at))
        });
    });
}

/// A raw pointer that chunks of one region may share. Each chunk must touch only its own part.
#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub *mut T);
// SAFETY: only a way to pass the pointer; every use states why its writes do not overlap.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// The pointer `i` elements in.
    ///
    /// # Safety
    /// As for [`pointer::add`].
    pub unsafe fn at(&self, i: usize) -> *mut T {
        // SAFETY: the caller's.
        unsafe { self.0.add(i) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_chunk_runs_once_and_nested_or_busy_callers_run_inline() {
        let p = Pool::new(4);
        for round in 0..2000usize {
            let n = round % 37;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.run(n, |i| {
                hits[i].fetch_add(1, Relaxed);
                if round % 100 == 0 {
                    p.run(3, |_| {
                        hits[i].fetch_add(1, Relaxed);
                    });
                }
            });
            let want = if round % 100 == 0 { 4 } else { 1 };
            assert!(hits.iter().all(|h| h.load(Relaxed) == want));
            if round % 500 == 0 {
                // long enough for the workers to fall asleep
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        // two threads sharing the pool
        let sum = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..2 {
                sc.spawn(|| {
                    for _ in 0..500 {
                        p.run(8, |i| {
                            sum.fetch_add(i, Relaxed);
                        });
                    }
                });
            }
        });
        assert_eq!(sum.load(Relaxed), 2 * 500 * 28);
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_survives() {
        let p = Pool::new(3);
        for bad in 0..8 {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                p.run(8, |i| assert!(i != bad));
            }));
            assert!(r.is_err());
        }
        let sum = AtomicUsize::new(0);
        p.run(10, |i| {
            sum.fetch_add(i, Relaxed);
        });
        assert_eq!(sum.load(Relaxed), 45);
    }
}
