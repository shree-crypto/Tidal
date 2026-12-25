// SPDX-License-Identifier: AGPL-3.0-only
//! Expert store: base planes in RAM (or mapped from the SSD, for models too big for that), low (refinement) planes read from SSD into a bounded
//! cache by background reader threads. Callers never wait for a read in decode: they ask whether a
//! refinement is ready, and if not they may queue one (subject to the per-token budget) and carry
//! on with the base plane. Prefill can fetch blocking.
//!
//! The cache capacity can change at run time (memory lending): shrinking evicts least recently
//! used entries; entries still loading are dropped when their read completes.

use crate::bundles::Layout;
use crate::dio::{AlignedBuf, DirectFile};
use crate::pack::PackMeta;
use anyhow::{Context, Result};
use crossbeam_channel::{unbounded, Receiver, Sender};
use parking_lot::{Condvar, Mutex};
use seismic_io::{CachePolicy, Reader, Want};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// I/O counters (all monotonic).
#[derive(Default)]
pub struct StoreStats {
    /// Low-record reads finished (failed background reads included).
    pub reads: AtomicU64,
    /// Bytes read (one low record per read).
    pub bytes_read: AtomicU64,
    /// Time spent inside reads, in nanoseconds (summed over reader threads).
    pub read_ns: AtomicU64,
    /// Blocking fetches that needed a read (prefill, exact mode), counted once each, including
    /// those that fell back to a private read.
    pub blocking_fetches: AtomicU64,
    /// Ready records evicted to make room.
    pub evictions: AtomicU64,
    /// reads that finished after their entry was evicted or that failed
    pub dropped_loads: AtomicU64,
    /// Refinement reads not issued because the expert scored no higher than the weakest cached
    /// one (frequency policy's admission screen).
    pub refused: AtomicU64,
    /// Bytes of base planes the base reader threads fetched from the SSD (see
    /// [`ExpertStore::base_soon`]).
    pub base_bytes_read: AtomicU64,
    /// Time the base reader threads spent reading, in nanoseconds (summed over threads).
    pub base_read_ns: AtomicU64,
    /// Experts whose base half was let go with their refinement (see [`ExpertStore::forget`]).
    pub base_dropped: AtomicU64,
    /// Experts read into free cache room by the up-front fill ([`ExpertStore::fill_step`]).
    pub fill_reads: AtomicU64,
}

/// Where low-plane reads go: magnitude's read engine (seismic-io: io_uring on Linux, overlapped
/// unbuffered ReadFile on Windows, deadline-ordered queue) or Tidal's own direct reader.
pub enum Backend {
    /// magnitude's seismic-io reader.
    Magnitude(Reader),
    /// Tidal's own positional reader ([`DirectFile`]).
    Direct(DirectFile),
    /// DeepSeek 3FS user-space ring I/O (`TIDAL_IO=3fs`).
    #[cfg(all(feature = "hf3fs", target_os = "linux"))]
    Hf3fs(crate::hf3fs::Reader),
}

impl Backend {
    fn read(&self, buf: &mut [u8], off: u64, urgent: bool) -> anyhow::Result<()> {
        match self {
            Backend::Magnitude(r) => {
                // a refinement nobody waits for is read ahead; a blocking fetch is due now
                let want = if urgent {
                    Want::now()
                } else {
                    Want::undated(1.0)
                };
                // never read past the end of the file
                let size = r.size();
                let n = (size.saturating_sub(off) as usize).min(buf.len());
                r.read_at([(off, &mut buf[..n])], want)?;
                Ok(())
            }
            Backend::Direct(f) => f.read_at(buf, off),
            #[cfg(all(feature = "hf3fs", target_os = "linux"))]
            Backend::Hf3fs(r) => r.read_at(buf, off),
        }
    }
    /// Short name of the reader, for logs.
    pub fn name(&self) -> &'static str {
        match self {
            Backend::Magnitude(_) => "magnitude seismic-io",
            Backend::Direct(f) => {
                if f.direct {
                    "tidal direct"
                } else {
                    "tidal buffered"
                }
            }
            #[cfg(all(feature = "hf3fs", target_os = "linux"))]
            Backend::Hf3fs(_) => "3FS usrbio",
        }
    }
}

/// One expert's refinement in the cache. A pack without channel bundles has one "bundle" per
/// record, so `n` and `to` are 0 or 1 and an entry is either loading or ready, as before.
struct Entry {
    /// planes in RAM: the row-major record when `n == nb`, else bundles `0..n` bundle-major
    buf: Option<Arc<AlignedBuf>>,
    /// bundles in RAM (a prefix)
    n: u8,
    /// bundles requested so far; a reader thread owns `n..to` while `to > n`. Capacity counts
    /// `to` bundles, so a read in flight already holds its room.
    to: u8,
    /// LRU clock of the latest use
    last: u64,
}

impl Entry {
    fn loading(&self) -> bool {
        self.to > self.n
    }
    /// Ready and not borrowed by a running expert or a read: may be evicted.
    fn evictable(&self) -> bool {
        !self.loading() && self.buf.as_ref().is_some_and(|b| Arc::strong_count(b) == 1)
    }
}

/// A queued read: (record key, first bundle, end bundle, urgent). Urgent reads are blocking
/// fetches someone waits on.
type ReadReq = (u32, u8, u8, bool);

/// Decayed history per expert. Gate-mass form, after APRO-MoE (arXiv 2612.16084, section 3.3):
/// `D = gamma^dt * D + g`, `gamma = 2^(-1/half_life)`, time counted in tokens; every token adds
/// a total gate weight of 1 per layer, so values compare across layers. Frequency form, after
/// the TierKV prototype's adaptive expert cache: one vote per expert per forward pass however many
/// tokens chose it (one cached copy saves one read), time counted in passes, and every demand
/// read is screened, so a cold expert that would only displace a hotter one is not read at all.
struct Mass {
    d: Vec<f32>,
    stamp: Vec<u64>,
    t: u64,
    ln_gamma: f64,
    /// one vote per (expert, pass) instead of the gate weight
    unit: bool,
    /// screen demand reads too, not only speculative ones
    screen: bool,
    /// votes go only to each token's first `vote_top` routed experts (the refinement candidates)
    vote_top: usize,
}

impl Mass {
    fn at(&self, k: usize) -> f32 {
        self.d[k] * ((self.t - self.stamp[k]) as f64 * self.ln_gamma).exp() as f32
    }
}

/// Keyed by `layer * experts + expert`; capacity is counted in bundles (whole records for a pack
/// without bundles).
struct Cache {
    map: HashMap<u32, Entry>,
    cap_slots: usize,
    clock: u64,
    /// recycled record buffers, so steady-state reads do not allocate
    free: Vec<AlignedBuf>,
    /// when set, eviction and admission follow gate mass instead of recency
    mass: Option<Mass>,
    /// tokens run so far (all passes), the clock for `protect`
    tok: u64,
    /// bytes of a whole low record (recycled buffers have this size)
    rec: usize,
    /// keys protected from eviction until the token clock passes the value (forecast, restore)
    protect: HashMap<u32, u64>,
    /// called with each evicted key: with the base planes on the SSD, lets the OS drop the
    /// expert's base half too, so both halves of an expert leave RAM together
    on_evict: Option<Box<dyn Fn(u32) + Send>>,
}

impl Cache {
    fn used(&self) -> usize {
        self.map.values().map(|e| e.to as usize).sum()
    }
    /// Eviction rank of a key: lower goes first.
    fn rank(&self, k: u32, last: u64) -> (f32, u64) {
        match &self.mass {
            Some(m) => (m.at(k as usize), last),
            None => (0.0, last),
        }
    }
    /// Evict ready entries until `want_free` more entries fit under the capacity: least recently
    /// used first, or lowest gate mass first when mass tracking is on. Entries still loading, or
    /// borrowed by a running expert (Arc shared), are never evicted. With mass tracking and an
    /// `incoming` key, an entry with at least the incoming expert's mass is never evicted for it
    /// (admission control). Returns false if not enough room could be made.
    fn make_room(&mut self, want_free: usize, stats: &StoreStats, incoming: Option<u32>) -> bool {
        self.make_room_keep(want_free, stats, incoming, None)
    }
    /// [`Cache::make_room`] that never evicts `keep` (the entry a read is about to extend).
    fn make_room_keep(
        &mut self,
        want_free: usize,
        stats: &StoreStats,
        incoming: Option<u32>,
        keep: Option<u32>,
    ) -> bool {
        // A resize must return spare allocations, even when borrowed entries
        // prevent us from evicting everything above the new limit.
        if want_free == 0 {
            self.free
                .truncate(self.cap_slots.saturating_sub(self.used()));
        }
        let floor = match (&self.mass, incoming) {
            (Some(m), Some(k)) => Some(m.at(k as usize)),
            _ => None,
        };
        while self.used() + want_free > self.cap_slots {
            let victim = self
                .map
                .iter()
                .filter(|(k, e)| e.evictable() && Some(**k) != keep)
                .map(|(k, e)| {
                    // protected entries go last, whatever their rank
                    let prot = self.protect.get(k).is_some_and(|&u| u > self.tok);
                    ((prot, self.rank(*k, e.last)), *k)
                })
                .min_by(|a, b| {
                    let ((pa, (ma, la)), (pb, (mb, lb))) = (a.0, b.0);
                    pa.cmp(&pb).then(ma.total_cmp(&mb)).then(la.cmp(&lb))
                })
                .map(|((_, r), k)| (r, k));
            match victim {
                Some(((m, _), _)) if floor.is_some_and(|f| m >= f) => return false,
                Some((_, k)) => {
                    if let Some(f) = &self.on_evict {
                        f(k);
                    }
                    if let Some(Entry { buf: Some(buf), .. }) = self.map.remove(&k) {
                        if let Ok(b) = Arc::try_unwrap(buf) {
                            // Only recycle a buffer for a replacement, never for a shrink.
                            if self.used() < self.cap_slots
                                && self.free.len() < 8
                                && b.len() == self.rec
                            {
                                self.free.push(b);
                            }
                        }
                    }
                    stats.evictions.fetch_add(1, Relaxed);
                }
                None => return false,
            }
        }
        true
    }
}

/// The planes an entry holds after a read of bundles `from..` lands: bundles `0..from` from
/// `old`, then `new`. A complete record is returned row-major (the kernels' layout); a partial one
/// stays bundle-major. Without a bundle layout the read is the whole row-major record.
fn join(
    lay: Option<Layout>,
    rec: usize,
    old: Option<&AlignedBuf>,
    from: u8,
    new: AlignedBuf,
) -> AlignedBuf {
    let Some(lay) = lay else { return new };
    let have = from as usize * lay.stride;
    let to = have + new.len();
    if to < lay.record() {
        let mut b = AlignedBuf::new(to);
        if let Some(o) = old {
            b.as_mut_slice()[..have].copy_from_slice(&o.as_slice()[..have]);
        }
        b.as_mut_slice()[have..].copy_from_slice(new.as_slice());
        return b;
    }
    let (from, st) = (from as usize, lay.stride);
    let mut row = AlignedBuf::new(rec);
    lay.unbundle_parts(
        |b| match (b < from, old) {
            (true, Some(o)) => &o.as_slice()[b * st..(b + 1) * st],
            _ => &new.as_slice()[(b - from) * st..(b - from + 1) * st],
        },
        row.as_mut_slice(),
    );
    row
}

/// Where the base planes are.
enum BasePlanes {
    Ram(AlignedBuf),
    /// Mapped read-only from [`BASE_PANELS`], already interleaved: the OS keeps the experts in use
    /// in RAM and drops others when memory runs short.
    Ssd(Arc<memmap2::Mmap>),
}

impl BasePlanes {
    fn as_slice(&self) -> &[u8] {
        match self {
            BasePlanes::Ram(b) => b.as_slice(),
            BasePlanes::Ssd(m) => m,
        }
    }
}

/// `base.bin` with 16 rows interleaved, as the kernels read it. Written beside `base.bin` the
/// first time a pack runs with its base planes on the SSD, which then no longer needs `base.bin`.
pub const BASE_PANELS: &str = "base.panels.bin";

/// Map [`BASE_PANELS`], writing it first if it is not there (a few MB of RAM at a time).
fn map_base(dir: &Path, rec: usize, len: usize, dims: (usize, usize)) -> Result<memmap2::Mmap> {
    use rayon::prelude::*;
    use std::io::{Read, Write};
    let path = dir.join(BASE_PANELS);
    if std::fs::metadata(&path).map_or(true, |m| m.len() != len as u64) {
        let mut f = std::fs::File::open(dir.join("base.bin")).context("open base.bin")?;
        let have = f.metadata()?.len();
        anyhow::ensure!(
            have == len as u64,
            "base.bin is {have} bytes, expected {len}"
        );
        // under another name until it is complete
        let tmp = dir.join(format!("{BASE_PANELS}.{}.tmp", std::process::id()));
        let mut write = || -> Result<()> {
            let mut out = std::fs::File::create(&tmp)?;
            let mut buf = vec![0u8; rec * 64];
            let mut left = len;
            while left > 0 {
                let n = left.min(buf.len());
                f.read_exact(&mut buf[..n])?;
                buf[..n]
                    .par_chunks_exact_mut(rec)
                    .for_each(|r| crate::panel::expert_base(r, dims.0, dims.1, true));
                out.write_all(&buf[..n])?;
                left -= n;
            }
            out.sync_all()?;
            drop(out);
            Ok(std::fs::rename(&tmp, &path)?)
        };
        write().map_err(|e| {
            std::fs::remove_file(&tmp).ok();
            e.context(format!("write {} (needs {len} bytes)", path.display()))
        })?;
    }
    let file = std::fs::File::open(&path)?;
    // SAFETY: a read-only map; as `open_with` says, pack files must stay unchanged meanwhile.
    Ok(unsafe { memmap2::Mmap::map(&file)? })
}

/// Threads that read ranges of the base planes file into the page cache, where the kernels then
/// find them through the map: with several reads in flight, as llama.cpp's expert reader does
/// (8 threads, 2 MB a read), where a page fault reads one small piece at a time. None with
/// `TIDAL_BASE_READERS=0`. The threads end with the store, when the sender is dropped.
fn base_readers(path: &Path, stats: &Arc<StoreStats>) -> Result<Option<Sender<(usize, usize)>>> {
    const PIECE: usize = 2 << 20;
    let n = match std::env::var("TIDAL_BASE_READERS") {
        Ok(v) => v.parse().context("TIDAL_BASE_READERS")?,
        Err(_) => 8,
    };
    // Windows' prefetch already reads in large pieces with several in flight, skipping pages
    // in RAM
    if n == 0 || cfg!(not(unix)) {
        return Ok(None);
    }
    let file =
        Arc::new(std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?);
    let (tx, rx) = unbounded::<(usize, usize)>();
    for _ in 0..n {
        let (rx, file, stats) = (rx.clone(), file.clone(), stats.clone());
        std::thread::spawn(move || {
            let mut buf = vec![0u8; PIECE];
            while let Ok((at, len)) = rx.recv() {
                let t = std::time::Instant::now();
                let mut done = 0;
                while done < len {
                    let n = PIECE.min(len - done);
                    #[cfg(unix)]
                    let r = std::os::unix::fs::FileExt::read_at(
                        &*file,
                        &mut buf[..n],
                        (at + done) as u64,
                    );
                    #[cfg(windows)]
                    let r = std::os::windows::fs::FileExt::seek_read(
                        &*file,
                        &mut buf[..n],
                        (at + done) as u64,
                    );
                    match r {
                        Ok(k) if k > 0 => done += k,
                        // only a hint: the kernels read the planes through the map anyway
                        _ => break,
                    }
                }
                stats.base_bytes_read.fetch_add(done as u64, Relaxed);
                stats
                    .base_read_ns
                    .fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
        });
    }
    Ok(Some(tx))
}

/// Let the OS drop `m[at..at + n]` from RAM: from this map, then from its file cache (the pages
/// are clean, the file is read only; a later read just reads them again).
fn drop_pages(m: &memmap2::Mmap, file: &std::fs::File, at: usize, n: usize) {
    #[cfg(unix)]
    {
        let a = at & !4095;
        let len = at + n - a;
        // SAFETY: a range inside a live read-only file map; MADV_DONTNEED on a shared file map
        // only unmaps pages, which fault in again from the file
        unsafe {
            libc::madvise(m.as_ptr().add(a) as *mut _, len, libc::MADV_DONTNEED);
        }
        // (pages another core touched a moment ago can stay until that core files them)
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: plain syscall on an open file
            unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    a as i64,
                    len as i64,
                    libc::POSIX_FADV_DONTNEED,
                )
            };
        }
    }
    let _ = (m, file, at, n);
}

/// Whether every page of `m[at..at + n]` is in RAM (always false where that cannot be asked).
fn in_ram(m: &memmap2::Mmap, at: usize, n: usize) -> bool {
    #[cfg(unix)]
    {
        let a = at & !4095;
        let len = at + n - a;
        let mut v = vec![0u8; len.div_ceil(4096)];
        // SAFETY: a range inside a live map, one byte of `v` per page of it.
        let r =
            unsafe { libc::mincore(m.as_ptr().add(a) as *mut _, len, v.as_mut_ptr() as *mut _) };
        r == 0 && v.iter().all(|&b| b & 1 == 1)
    }
    #[cfg(not(unix))]
    {
        let _ = (m, at, n);
        false
    }
}

/// Ask the OS to start reading `m[at..at + n]`. Only a hint: whoever needs a page waits for it.
fn read_soon(m: &memmap2::Mmap, at: usize, n: usize) {
    #[cfg(unix)]
    {
        // one request is cut short at the largest transfer of the device, so ask in pieces
        const PIECE: usize = 256 << 10;
        let (mut a, end) = (at & !4095, at + n);
        while a < end {
            let _ = m.advise_range(memmap2::Advice::WillNeed, a, PIECE.min(end - a));
            a += PIECE;
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Range(*const u8, usize);
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn PrefetchVirtualMemory(
                process: *mut std::ffi::c_void,
                n: usize,
                ranges: *const Range,
                flags: u32,
            ) -> i32;
        }
        let r = Range(m[at..at + n].as_ptr(), n);
        // SAFETY: one range inside a live map.
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0) };
    }
}

/// Expert planes of one pack: base planes in RAM, low planes on SSD behind a bounded cache.
pub struct ExpertStore {
    /// Number of layers.
    pub layers: usize,
    /// Experts per layer.
    pub experts: usize,
    /// Bytes of base planes per (layer, expert).
    pub base_rec: usize,
    /// On-disk stride of one low record (payload padded to 4096 bytes).
    pub low_rec: usize,
    /// Payload bytes of one low record.
    pub low_payload: usize,
    /// Layers whose base planes are in RAM (all of them unless opened with
    /// [`ExpertStore::open_layers`] for a pipeline stage).
    pub held: std::ops::Range<usize>,
    /// channel-bundle layout of the low records (see [`crate::bundles`]), if the pack has one
    pub bundles: Option<Layout>,
    /// bundles per record (1 without bundles) and bytes per bundle (the cache's unit)
    pub nb: usize,
    /// Bytes of one cache unit: a bundle, or a whole record for a pack without bundles.
    pub unit: usize,
    base: BasePlanes,
    /// Ranges of [`BASE_PANELS`] for the base reader threads, when the base planes are on the SSD.
    base_tx: Option<Sender<(usize, usize)>>,
    base_len: usize,
    /// (hidden, inter) of the experts
    dims: (usize, usize),
    /// base and low planes in RAM have 16 rows interleaved (see [`crate::panel`])
    panels: Arc<AtomicBool>,
    cache: Arc<(Mutex<Cache>, Condvar)>,
    tx: Sender<ReadReq>,
    /// I/O counters, shared with the reader threads.
    pub stats: Arc<StoreStats>,
    /// Reads bypass the OS page cache: as requested for magnitude, as achieved for the direct
    /// reader, always for 3FS.
    pub direct: bool,
    file: Arc<Backend>,
    /// refinements pinned in RAM outside the cache (sensitivity floor, technique 9)
    pinned: HashMap<u32, Arc<AlignedBuf>>,
    /// a prompt in an exact mode is running: its reads fill free room only, evicting nothing
    /// (see [`ExpertStore::set_prompt`])
    prompt: AtomicBool,
    /// `TIDAL_PROMPT_EVICTS=1`: prompts evict as before, to compare
    prompt_evicts: bool,
    /// up-front fill (base planes on the SSD; `TIDAL_FILL=1` or [`ExpertStore::enable_fill`]):
    /// see [`ExpertStore::fill_step`]
    fill: std::sync::OnceLock<Fill>,
    /// where the fill keeps its use counts (`usage.u32` in the pack)
    usage_path: std::path::PathBuf,
}

/// How often each expert was used (kept in `usage.u32` beside the pack across runs, earlier
/// runs' counts halved at each save), and the experts still to
/// read into RAM's free room because those counts rank them high.
struct Fill {
    /// counts from earlier runs (layer * experts + expert), as loaded
    before: Vec<u32>,
    /// this run's counts
    uses: Vec<AtomicU64>,
    /// uses counted since the last save
    since: AtomicU64,
    /// keys still to read, the likeliest last
    todo: Mutex<Vec<u32>>,
}

/// Uses between two saves of the counts: about 13 tokens of Qwen3.6 (40 layers, 8 experts a
/// token), so a server stopped by a signal, which skips the save on exit, loses little.
const SAVE_EVERY: u64 = 1 << 12;

impl ExpertStore {
    /// Open the store, picking the reader from `TIDAL_IO` (`direct`, `3fs`; default magnitude).
    pub fn open(
        dir: &Path,
        meta: &PackMeta,
        cache_bytes: usize,
        readers: usize,
        try_direct: bool,
    ) -> Result<Self> {
        let magnitude_io = std::env::var("TIDAL_IO")
            .map(|v| v != "direct" && v != "3fs")
            .unwrap_or(true);
        Self::open_with(dir, meta, cache_bytes, readers, try_direct, magnitude_io)
    }

    /// Open the store holding only the base planes of `layers` (a pipeline stage's shard):
    /// the other layers' records are never read. Picks the reader as [`ExpertStore::open`].
    pub fn open_layers(
        dir: &Path,
        meta: &PackMeta,
        layers: std::ops::Range<usize>,
        cache_bytes: usize,
        readers: usize,
        try_direct: bool,
    ) -> Result<Self> {
        let magnitude_io = std::env::var("TIDAL_IO")
            .map(|v| v != "direct" && v != "3fs")
            .unwrap_or(true);
        Self::open_range(
            dir,
            meta,
            layers,
            cache_bytes,
            readers,
            try_direct,
            magnitude_io,
            false,
        )
    }

    /// Open the store with the base planes left on the SSD, for models whose base planes do not
    /// fit in RAM. A read that comes late costs time here, not precision. Picks the reader of the
    /// low planes as [`ExpertStore::open`].
    pub fn open_base_on_ssd(
        dir: &Path,
        meta: &PackMeta,
        cache_bytes: usize,
        readers: usize,
        try_direct: bool,
    ) -> Result<Self> {
        anyhow::ensure!(
            crate::panel::isa().is_some()
                && meta.bundles == 0
                && crate::panel::fits(meta.config.hidden, meta.config.inter),
            "base planes on the SSD need the interleaved kernels: x86-64 with AVX2, a pack \
             without channel bundles, TIDAL_NO_PANELS unset"
        );
        let magnitude_io = std::env::var("TIDAL_IO")
            .map(|v| v != "direct" && v != "3fs")
            .unwrap_or(true);
        let all = 0..meta.config.layers;
        Self::open_range(
            dir,
            meta,
            all,
            cache_bytes,
            readers,
            try_direct,
            magnitude_io,
            true,
        )
    }

    /// Open the store with an explicit reader choice (`magnitude_io` false: Tidal's own reader).
    /// Pack files must remain unchanged for the lifetime of the store.
    pub fn open_with(
        dir: &Path,
        meta: &PackMeta,
        cache_bytes: usize,
        readers: usize,
        try_direct: bool,
        magnitude_io: bool,
    ) -> Result<Self> {
        let all = 0..meta.config.layers;
        Self::open_range(
            dir,
            meta,
            all,
            cache_bytes,
            readers,
            try_direct,
            magnitude_io,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_range(
        dir: &Path,
        meta: &PackMeta,
        held: std::ops::Range<usize>,
        cache_bytes: usize,
        readers: usize,
        try_direct: bool,
        magnitude_io: bool,
        base_on_ssd: bool,
    ) -> Result<Self> {
        use std::io::{Read, Seek, SeekFrom};
        let cfg = &meta.config;
        let records = cfg
            .layers
            .checked_mul(cfg.experts)
            .context("expert count overflows")?;
        let want = records
            .checked_mul(meta.base_rec)
            .context("base.bin size overflows")?;
        let expected = records
            .checked_mul(meta.low_rec)
            .filter(|&bytes| bytes > 0)
            .context("invalid low.bin size")?;
        anyhow::ensure!(
            held.start < held.end && held.end <= cfg.layers,
            "layers {}..{} are not inside the model's 0..{}",
            held.start,
            held.end,
            cfg.layers
        );
        // layer-major records: a stage reads one contiguous slice
        let lb = cfg.experts * meta.base_rec;
        let base_len = held.len() * lb;
        let dims = (cfg.hidden, cfg.inter);
        let base = if base_on_ssd {
            BasePlanes::Ssd(Arc::new(map_base(dir, meta.base_rec, want, dims)?))
        } else {
            let mut f = std::fs::File::open(dir.join("base.bin")).context("open base.bin")?;
            let have = f.metadata()?.len() as usize;
            anyhow::ensure!(have == want, "base.bin is {have} bytes, expected {want}");
            let mut base = AlignedBuf::new(base_len);
            f.seek(SeekFrom::Start((held.start * lb) as u64))?;
            f.read_exact(&mut base.as_mut_slice()[..base_len])
                .context("read base.bin")?;
            BasePlanes::Ram(base)
        };
        let panels = Arc::new(AtomicBool::new(base_on_ssd));
        let low = dir.join("low.bin");
        // A short tail read can leave another expert's bytes in a recycled buffer.
        let size = std::fs::metadata(&low).context("stat low.bin")?.len();
        anyhow::ensure!(
            size == expected as u64,
            "low.bin is {size} bytes, expected {expected}"
        );
        #[cfg(all(feature = "hf3fs", target_os = "linux"))]
        let use_3fs = std::env::var("TIDAL_IO").as_deref() == Ok("3fs");
        #[cfg(not(all(feature = "hf3fs", target_os = "linux")))]
        let use_3fs = false;
        let backend = if use_3fs {
            #[cfg(all(feature = "hf3fs", target_os = "linux"))]
            {
                Backend::Hf3fs(crate::hf3fs::Reader::open(&low)?)
            }
            #[cfg(not(all(feature = "hf3fs", target_os = "linux")))]
            unreachable!()
        } else if magnitude_io {
            let policy = if try_direct {
                CachePolicy::Uncached
            } else {
                CachePolicy::Cached
            };
            match Reader::open(&low, policy) {
                Ok(r) => Backend::Magnitude(r),
                Err(e) => {
                    eprintln!("magnitude reader unavailable ({e}); using Tidal's direct reader");
                    Backend::Direct(DirectFile::open(&low, try_direct)?)
                }
            }
        } else {
            Backend::Direct(DirectFile::open(&low, try_direct)?)
        };
        let direct = match &backend {
            // magnitude bypasses the page cache only on Linux (O_DIRECT), macOS (F_NOCACHE) and
            // Windows; elsewhere it falls back to cached reads
            Backend::Magnitude(_) => {
                try_direct && cfg!(any(target_os = "linux", target_os = "macos", windows))
            }
            Backend::Direct(f) => f.direct,
            #[cfg(all(feature = "hf3fs", target_os = "linux"))]
            Backend::Hf3fs(_) => true,
        };
        let file = Arc::new(backend);
        let bundles = Layout::of(meta);
        let (nb, unit) = bundles.map_or((1, meta.low_rec), |l| (l.nb, l.stride));
        let stats = Arc::new(StoreStats::default());
        // one cache for both halves: with the base on the SSD, an expert's base half leaves RAM
        // when its refinement does (TIDAL_ONE_CACHE=0: the OS keeps base pages by its own rule)
        let on_evict = match &base {
            BasePlanes::Ssd(m) if std::env::var("TIDAL_ONE_CACHE").as_deref() != Ok("0") => {
                // weak: the map goes with the store, not with the reader threads' last
                // hold on the cache (a live map keeps its pages in the OS's cache)
                let (m, st, rec) = (Arc::downgrade(m), stats.clone(), meta.base_rec);
                let f = std::fs::File::open(dir.join(BASE_PANELS))?;
                // keys are layer * experts + expert, and the map covers the whole file
                Some(Box::new(move |k: u32| {
                    let Some(m) = m.upgrade() else { return };
                    drop_pages(&m, &f, k as usize * rec, rec);
                    st.base_dropped.fetch_add(1, Relaxed);
                }) as Box<dyn Fn(u32) + Send>)
            }
            _ => None,
        };
        let cache = Arc::new((
            Mutex::new(Cache {
                rec: meta.low_rec,
                map: HashMap::new(),
                cap_slots: cache_bytes / unit,
                clock: 0,
                free: Vec::new(),
                mass: None,
                tok: 0,
                protect: HashMap::new(),
                on_evict,
            }),
            Condvar::new(),
        ));
        let (tx, rx): (Sender<ReadReq>, Receiver<ReadReq>) = unbounded();
        // reader threads live until the store (and with it `tx`) is dropped
        for _ in 0..readers.max(1) {
            let rx = rx.clone();
            let cache = cache.clone();
            let file = file.clone();
            let stats = stats.clone();
            let rec = meta.low_rec;
            let panels = panels.clone();
            std::thread::spawn(move || {
                while let Ok((key, from, to, urgent)) = rx.recv() {
                    let len = (to - from) as usize * unit;
                    let mut buf = {
                        let mut c = cache.0.lock();
                        match c.free.pop() {
                            Some(b) if len == rec => b,
                            other => {
                                if let Some(b) = other {
                                    c.free.push(b);
                                }
                                AlignedBuf::new(len)
                            }
                        }
                    };
                    let t = std::time::Instant::now();
                    let off = key as u64 * rec as u64 + from as u64 * unit as u64;
                    let ok = match file.read(buf.as_mut_slice(), off, urgent) {
                        Ok(()) => true,
                        Err(e) => {
                            // the expert just runs on its base plane; say so once, not per read
                            static WARNED: std::sync::Once = std::sync::Once::new();
                            WARNED.call_once(|| {
                                eprintln!("warning: SSD read failed ({e:#}); affected experts use base planes")
                            });
                            false
                        }
                    };
                    stats
                        .read_ns
                        .fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                    if ok && panels.load(Relaxed) {
                        crate::panel::expert_low(buf.as_mut_slice(), dims.0, dims.1);
                    }
                    stats.reads.fetch_add(1, Relaxed);
                    stats.bytes_read.fetch_add(len as u64, Relaxed);
                    // assemble the new planes outside the lock (a bundle record is reordered
                    // here); the entry's planes cannot change meanwhile, its read is in flight
                    let old = cache.0.lock().map.get(&key).and_then(|e| e.buf.clone());
                    let joined = ok.then(|| join(bundles, rec, old.as_deref(), from, buf));
                    drop(old);
                    let mut c = cache.0.lock();
                    let still_wanted = c.map.get(&key).is_some_and(|e| e.n == from && e.to == to);
                    // the cache may have shrunk while this read was in flight (memory lending);
                    // `used()` counts this read, so keep it only if it still fits
                    let fits = c.used() <= c.cap_slots;
                    if let (Some(j), true, true) = (joined, still_wanted, fits) {
                        c.clock += 1;
                        let last = c.clock;
                        let e = c.map.get_mut(&key).unwrap();
                        e.buf = Some(Arc::new(j));
                        e.n = to;
                        e.last = last;
                    } else {
                        if still_wanted {
                            let e = c.map.get_mut(&key).unwrap();
                            e.to = e.n;
                            if e.n == 0 {
                                c.map.remove(&key);
                            }
                        }
                        stats.dropped_loads.fetch_add(1, Relaxed);
                    }
                    drop(c);
                    cache.1.notify_all();
                }
            });
        }
        let base_tx = match base_on_ssd {
            true => base_readers(&dir.join(BASE_PANELS), &stats)?,
            false => None,
        };
        Ok(Self {
            layers: cfg.layers,
            experts: cfg.experts,
            base_rec: meta.base_rec,
            low_rec: meta.low_rec,
            low_payload: meta.low_payload,
            held,
            bundles,
            nb,
            unit,
            base,
            base_tx,
            base_len,
            dims,
            panels,
            cache,
            tx,
            stats,
            direct,
            file,
            fill: std::sync::OnceLock::new(),
            usage_path: dir.join("usage.u32"),
            prompt: AtomicBool::new(false),
            prompt_evicts: std::env::var("TIDAL_PROMPT_EVICTS").as_deref() == Ok("1"),
            pinned: HashMap::new(),
        })
    }

    /// Record key of expert `e` in layer `l` (`layer * experts + expert`).
    #[inline]
    pub fn key(&self, l: usize, e: usize) -> u32 {
        (l * self.experts + e) as u32
    }

    /// Every held expert's base planes, in key order (layer-major), starting at layer
    /// `held.start`.
    pub fn base_all(&self) -> &[u8] {
        &self.base.as_slice()[..self.base_len]
    }

    /// Whether the planes this store hands out have 16 rows interleaved.
    pub fn panels(&self) -> bool {
        self.panels.load(Relaxed)
    }

    /// Interleave the base planes in place and hand out low planes the same way, or go back to
    /// rows (the pack's layout, which the GPU code reads). Empties the refinement cache. Returns
    /// false, changing nothing, if the experts' shape has no interleaved form, the pack has
    /// channel bundles (their partial records are read row by row) or the base is on the SSD.
    pub fn use_panels(&mut self, on: bool) -> bool {
        let (h, i) = self.dims;
        if on == self.panels() {
            return true;
        }
        if !crate::panel::fits(h, i) || self.bundles.is_some() {
            return false;
        }
        if self.base_on_ssd() {
            return false;
        }
        self.clear();
        let pinned: Vec<u32> = self.pinned.drain().map(|(k, _)| k).collect();
        use rayon::prelude::*;
        if let BasePlanes::Ram(base) = &mut self.base {
            base.as_mut_slice()[..self.base_len]
                .par_chunks_exact_mut(self.base_rec)
                .for_each(|r| crate::panel::expert_base(r, h, i, on));
        }
        self.panels.store(on, Relaxed);
        self.pin(&pinned);
        true
    }

    /// Base planes (gate, up, down) of expert `e` in layer `l`. Panics if `l` is not held.
    pub fn base(&self, l: usize, e: usize) -> &[u8] {
        assert!(
            self.held.contains(&l),
            "layer {l} is not held by this store"
        );
        let k = (l - self.held.start) * self.experts + e;
        &self.base.as_slice()[k * self.base_rec..(k + 1) * self.base_rec]
    }

    /// Copies of expert `e`'s base record and of `low`, a complete low record this store handed
    /// out, row by row as in the pack, whichever way the planes are kept in RAM. Code that looks
    /// inside a record, other than the panel kernels, reads it through this.
    pub fn rows(&self, l: usize, e: usize, low: Option<&AlignedBuf>) -> (Vec<u8>, Option<Vec<u8>>) {
        let mut base = self.base(l, e).to_vec();
        let mut low = low.map(|b| b.as_slice().to_vec());
        if self.panels() {
            let (h, i) = self.dims;
            crate::panel::expert_base(&mut base, h, i, false);
            if let Some(low) = &mut low {
                crate::panel::expert_low_rows(low, h, i);
            }
        }
        (base, low)
    }

    /// Name of the SSD reader in use.
    pub fn io_name(&self) -> &'static str {
        self.file.name()
    }
    /// Bytes of base planes held in RAM: 0 with the base on the SSD, where the OS decides.
    pub fn base_bytes_total(&self) -> usize {
        match self.base {
            BasePlanes::Ram(_) => self.base_len,
            BasePlanes::Ssd(_) => 0,
        }
    }

    /// Whether the base planes stay on the SSD.
    pub fn base_on_ssd(&self) -> bool {
        matches!(self.base, BasePlanes::Ssd(_))
    }

    /// Start reading these experts' base planes, if they are on the SSD: on the base reader
    /// threads, or as hints to the OS with `TIDAL_BASE_READERS=0`.
    pub fn base_soon(&self, l: usize, experts: impl Iterator<Item = usize>) {
        if let BasePlanes::Ssd(m) = &self.base {
            for e in experts {
                let at = (l * self.experts + e) * self.base_rec;
                match &self.base_tx {
                    // planes already in RAM would only be copied
                    Some(tx) if !in_ram(m, at, self.base_rec) => {
                        let _ = tx.send((at, self.base_rec));
                    }
                    Some(_) => {}
                    None => read_soon(m, at, self.base_rec),
                }
            }
        }
    }

    /// The complete refinement planes (row-major) if they are in RAM (marks them recently used).
    pub fn try_low(&self, l: usize, e: usize) -> Option<Arc<AlignedBuf>> {
        match self.try_low_partial(l, e) {
            Some((b, n)) if n == self.nb => Some(b),
            _ => None,
        }
    }

    /// The refinement planes in RAM and how many bundles they cover (marks them recently used):
    /// `n == nb` is the complete row-major record, a smaller `n` bundles `0..n` bundle-major.
    pub fn try_low_partial(&self, l: usize, e: usize) -> Option<(Arc<AlignedBuf>, usize)> {
        let k = self.key(l, e);
        if let Some(b) = self.pinned.get(&k) {
            return Some((b.clone(), self.nb));
        }
        let mut c = self.cache.0.lock();
        c.clock += 1;
        let now = c.clock;
        match c.map.get_mut(&k) {
            Some(en) if en.n > 0 => {
                en.last = now;
                en.buf.clone().map(|b| (b, en.n as usize))
            }
            _ => None,
        }
    }

    /// Like `try_low`, but if the planes are being read, wait for them until `until`.
    pub fn wait_low(
        &self,
        l: usize,
        e: usize,
        until: std::time::Instant,
    ) -> Option<Arc<AlignedBuf>> {
        {
            let mut c = self.cache.0.lock();
            while c.map.get(&self.key(l, e)).is_some_and(|x| x.to > x.n) {
                if self.cache.1.wait_until(&mut c, until).timed_out() {
                    break;
                }
            }
        }
        self.try_low(l, e)
    }

    /// Cache state of an expert's low planes: 0 absent (or partial with no read in flight),
    /// 1 loading, 2 complete.
    pub fn state(&self, l: usize, e: usize) -> u8 {
        if self.pinned.contains_key(&self.key(l, e)) {
            return 2;
        }
        let c = self.cache.0.lock();
        match c.map.get(&self.key(l, e)) {
            Some(en) if en.n as usize == self.nb => 2,
            Some(en) if en.loading() => 1,
            _ => 0,
        }
    }

    /// Queue an asynchronous read of the rest of the record. Returns true if a new read was
    /// issued; false if the planes are already complete or loading, or no room could be made.
    pub fn request(&self, l: usize, e: usize) -> bool {
        self.request_with(l, e, self.nb, false)
    }

    /// Like `request`, but with mass tracking on, only evicts entries lighter than this expert
    /// (for speculative reads, so they never push out a heavier refinement).
    pub fn request_if_heavier(&self, l: usize, e: usize) -> bool {
        self.request_with(l, e, self.nb, true)
    }

    /// Queue a read of the next `k` bundles of an expert's refinement (one contiguous read).
    /// Returns the bytes queued, 0 if nothing was (complete, loading, or no room).
    pub fn request_bundles(&self, l: usize, e: usize, k: usize) -> usize {
        let before = self.have_to(l, e);
        if self.request_with(l, e, k.max(1), false) {
            (self.have_to(l, e) - before) * self.unit
        } else {
            0
        }
    }

    /// Bundles in RAM or requested for an expert.
    fn have_to(&self, l: usize, e: usize) -> usize {
        let c = self.cache.0.lock();
        c.map.get(&self.key(l, e)).map_or(0, |en| en.to as usize)
    }

    fn request_with(&self, l: usize, e: usize, k: usize, admission: bool) -> bool {
        let key = self.key(l, e);
        if self.pinned.contains_key(&key) {
            return false;
        }
        let mut c = self.cache.0.lock();
        let from = match c.map.get(&key) {
            Some(en) if en.loading() || en.n as usize == self.nb => return false,
            Some(en) => en.n as usize,
            None => 0,
        };
        let to = (from + k).min(self.nb);
        let screened = admission || c.mass.as_ref().is_some_and(|m| m.screen);
        let incoming = if screened { Some(key) } else { None };
        if c.cap_slots == 0 || self.keeps(&c, to - from) {
            return false;
        }
        if !c.make_room_keep(to - from, &self.stats, incoming, Some(key)) {
            if screened && !admission {
                self.stats.refused.fetch_add(1, Relaxed);
            }
            return false;
        }
        let en = c.map.entry(key).or_insert(Entry {
            buf: None,
            n: 0,
            to: 0,
            last: 0,
        });
        en.to = to as u8;
        drop(c);
        let _ = self.tx.send((key, from as u8, to as u8, false));
        true
    }

    /// Fetch the complete refinement planes, waiting for the read if needed (prefill and exact
    /// mode). With no room in the cache the planes are read into a private buffer instead.
    /// Returns None only if the read fails.
    pub fn fetch_blocking(&self, l: usize, e: usize) -> Option<Arc<AlignedBuf>> {
        let k = self.key(l, e);
        if let Some(b) = self.pinned.get(&k) {
            return Some(b.clone());
        }
        let mut issued = false;
        loop {
            let from;
            {
                let mut c = self.cache.0.lock();
                c.clock += 1;
                let now = c.clock;
                let (n, loading) = match c.map.get_mut(&k) {
                    Some(en) if en.n as usize == self.nb => {
                        en.last = now;
                        return en.buf.clone();
                    }
                    Some(en) => (en.n as usize, en.loading()),
                    None => (0, false),
                };
                if loading {
                    self.cache.1.wait(&mut c);
                    continue;
                }
                if issued {
                    // our read finished but the planes are not complete (evicted by a shrink,
                    // or the read failed): read privately; this fetch was already counted
                    drop(c);
                    return self.read_private(l, e).map(Arc::new);
                }
                self.stats.blocking_fetches.fetch_add(1, Relaxed);
                if c.cap_slots == 0
                    || self.keeps(&c, self.nb - n)
                    || !c.make_room_keep(self.nb - n, &self.stats, None, Some(k))
                {
                    // no room in the cache: read straight into a private buffer
                    drop(c);
                    return self.read_private(l, e).map(Arc::new);
                }
                c.map
                    .entry(k)
                    .or_insert(Entry {
                        buf: None,
                        n: 0,
                        to: 0,
                        last: 0,
                    })
                    .to = self.nb as u8;
                issued = true;
                from = n;
            }
            let _ = self.tx.send((k, from as u8, self.nb as u8, true));
        }
    }

    /// Read an expert's complete low planes (row-major) into a buffer outside the cache. The
    /// caller counts the fetch.
    fn read_private(&self, l: usize, e: usize) -> Option<AlignedBuf> {
        let mut buf = AlignedBuf::new(self.low_rec);
        let t = std::time::Instant::now();
        self.file
            .read(
                buf.as_mut_slice(),
                self.key(l, e) as u64 * self.low_rec as u64,
                true,
            )
            .ok()?;
        self.stats
            .read_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        self.stats.reads.fetch_add(1, Relaxed);
        self.stats
            .bytes_read
            .fetch_add(self.low_rec as u64, Relaxed);
        let mut buf = join(self.bundles, self.low_rec, None, 0, buf);
        if self.panels() {
            crate::panel::expert_low(buf.as_mut_slice(), self.dims.0, self.dims.1);
        }
        Some(buf)
    }

    /// Count expert uses across runs and fill RAM's free room with the likeliest experts (base
    /// planes on the SSD only; a no-op otherwise or if already on).
    pub fn enable_fill(&self) {
        if !self.base_on_ssd() {
            return;
        }
        self.fill.get_or_init(|| {
            let n = self.layers * self.experts;
            let before = std::fs::read(&self.usage_path)
                .ok()
                .filter(|b| b.len() == n * 4)
                .map(|b| {
                    b.chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                })
                .unwrap_or_else(|| vec![0; n]);
            Fill {
                before,
                uses: (0..n).map(|_| AtomicU64::new(0)).collect(),
                since: AtomicU64::new(0),
                todo: Mutex::new(Vec::new()),
            }
        });
    }

    /// Write this run's use counts, with half of the earlier runs', to `usage.u32` for the next
    /// run's fill.
    pub fn save_uses(&self) {
        let Some(f) = self.fill.get() else { return };
        let counts: Vec<u8> = f
            .uses
            .iter()
            .zip(&f.before)
            .flat_map(|(u, &b)| {
                ((u.load(Relaxed) + b as u64 / 2).min(u32::MAX as u64) as u32).to_le_bytes()
            })
            .collect();
        // under another name until complete; a pack on a read-only disk just keeps none
        let tmp = self
            .usage_path
            .with_extension(format!("{}.tmp", std::process::id()));
        if std::fs::write(&tmp, counts).is_ok() {
            let _ = std::fs::rename(&tmp, &self.usage_path);
        }
    }

    /// Earlier runs' use counts of the experts (layer * experts + expert), if the up-front fill
    /// is on and a run left some.
    pub fn profile(&self) -> Option<&[u32]> {
        self.fill
            .get()
            .map(|f| &f.before[..])
            .filter(|b| b.iter().any(|&c| c > 0))
    }

    /// Count the uses of layer `l`'s experts in `routes`; every so often the counts (with half
    /// of the earlier runs') go to `usage.u32` in the pack, for the next run's fill.
    pub fn count_uses(&self, l: usize, used: impl Iterator<Item = usize>) {
        let Some(f) = self.fill.get() else { return };
        let mut n = 0;
        for e in used {
            f.uses[self.key(l, e) as usize].fetch_add(1, Relaxed);
            n += 1;
        }
        if f.since.fetch_add(n, Relaxed) + n >= SAVE_EVERY {
            f.since.store(0, Relaxed);
            self.save_uses();
        }
    }

    /// Plan the up-front fill: the experts earlier runs used most, except those `skip` names
    /// (the GPU's), go into RAM's free room, one at a time, when no read is waiting.
    pub fn plan_fill(&self, skip: impl Fn(usize, usize) -> bool) {
        let Some(f) = self.fill.get() else { return };
        let ne = self.experts;
        let mut keys: Vec<u32> = (0..f.before.len() as u32)
            .filter(|&k| f.before[k as usize] > 0 && !skip(k as usize / ne, k as usize % ne))
            .collect();
        // the likeliest last, for pop
        keys.sort_by_key(|&k| f.before[k as usize]);
        *f.todo.lock() = keys;
    }

    /// Experts the up-front fill still plans to read.
    pub fn fill_left(&self) -> usize {
        self.fill.get().map_or(0, |f| f.todo.lock().len())
    }

    /// One step of the up-front fill: when no read is in flight and the cache has free room,
    /// start reading the next likeliest expert, both halves. Builds on Magnitude's seeding of
    /// its tiers by expected use; the counts here outlast the run.
    /// Returns whether it started a read.
    pub fn fill_step(&self) -> bool {
        let Some(f) = self.fill.get() else {
            return false;
        };
        {
            let c = self.cache.0.lock();
            if c.used() + self.nb > c.cap_slots || c.map.values().any(|e| e.loading()) {
                return false;
            }
        }
        // skip the experts already read (a prompt read them, say)
        while let Some(k) = f.todo.lock().pop() {
            let (l, e) = (k as usize / self.experts, k as usize % self.experts);
            if self.have_to(l, e) >= self.nb {
                continue;
            }
            if self.request(l, e) {
                self.stats.fill_reads.fetch_add(1, Relaxed);
                self.base_soon(l, std::iter::once(e));
                return true;
            }
            return false;
        }
        false
    }

    /// Say whether the reads that follow are a prompt's in an exact mode. Those fill the cache's
    /// free room but evict nothing: a long prompt touches nearly every expert once, and would
    /// otherwise replace the experts the answer is written with (on an L4, writing after a long
    /// prompt fell from 21 to 13 tok/s). The prompt then reads the experts that do not fit for
    /// itself, each once per batch.
    pub fn set_prompt(&self, on: bool) {
        self.prompt.store(on && !self.prompt_evicts, Relaxed);
    }

    /// Whether a read for `need` more units must not evict (a prompt's, the cache being full).
    fn keeps(&self, c: &Cache, need: usize) -> bool {
        self.prompt.load(Relaxed) && c.used() + need > c.cap_slots
    }

    /// Let go of expert `(l, e)` in RAM, the GPU now holding it: its refinement leaves the cache
    /// (unless a running expert borrows it) and, with the base on the SSD, its base half leaves
    /// the OS's file cache, so RAM holds no expert the GPU has.
    pub fn forget(&self, l: usize, e: usize) {
        let k = self.key(l, e);
        let mut c = self.cache.0.lock();
        let gone = match c.map.get(&k) {
            Some(en) if en.evictable() => c.map.remove(&k).is_some(),
            Some(_) => false,
            None => true,
        };
        if gone {
            if let Some(f) = &c.on_evict {
                f(k);
            }
        }
    }

    /// Change the cache capacity (bytes). Shrinking evicts LRU ready entries.
    pub fn set_capacity(&self, bytes: usize) {
        let mut c = self.cache.0.lock();
        c.cap_slots = bytes / self.unit;
        let stats = self.stats.clone();
        c.make_room(0, &stats, None);
    }

    /// Rank cached refinements by decayed gate mass instead of recency, and refuse to evict an
    /// expert for one with less mass (APRO-MoE's importance signal, arXiv 2612.16084).
    /// `half_life` is in tokens.
    pub fn track_mass(&self, half_life: f64) {
        self.track(half_life, None);
    }

    /// Rank cached refinements by decayed use frequency (one vote per expert per forward pass,
    /// history kept after eviction) and admit a missing refinement only if it outscores the
    /// weakest evictable one; otherwise no read is queued and the expert runs on its base plane.
    /// From the TierKV prototype's adaptive expert cache. `half_life` is in forward passes;
    /// `vote_top` limits votes to each token's top routed experts (pass `--refine-top`: experts
    /// that are never refined would only compete with candidates for the cache).
    pub fn track_freq(&self, half_life: f64, vote_top: usize) {
        self.track(half_life, Some(vote_top.max(1)));
    }

    /// How many of each token's routed experts (in gate order) `observe` should be given.
    pub fn vote_top(&self) -> usize {
        match &self.cache.0.lock().mass {
            Some(m) => m.vote_top,
            None => 0,
        }
    }

    fn track(&self, half_life: f64, freq: Option<usize>) {
        let n = self.layers * self.experts;
        self.cache.0.lock().mass = Some(Mass {
            d: vec![0.0; n],
            stamp: vec![0; n],
            t: 0,
            ln_gamma: -std::f64::consts::LN_2 / half_life.max(1.0),
            unit: freq.is_some(),
            screen: freq.is_some(),
            vote_top: freq.unwrap_or(usize::MAX),
        });
    }

    /// Whether gate-mass tracking is on.
    pub fn tracks_mass(&self) -> bool {
        self.cache.0.lock().mass.is_some()
    }

    /// Record the gate weights that layer `l`'s router gave its chosen experts in this pass.
    pub fn observe(&self, l: usize, uses: impl Iterator<Item = (usize, f32)>) {
        let mut c = self.cache.0.lock();
        if let Some(m) = &mut c.mass {
            for (e, w) in uses {
                let k = l * self.experts + e;
                if m.unit && m.stamp[k] == m.t && m.d[k] > 0.0 {
                    continue; // already voted in this pass
                }
                m.d[k] = m.at(k) + if m.unit { 1.0 } else { w };
                m.stamp[k] = m.t;
            }
        }
    }

    /// Advance the mass and protection clocks by `tokens` (once per forward pass, after
    /// `observe`); the frequency policy counts passes on its mass clock.
    pub fn tick(&self, tokens: usize) {
        let mut c = self.cache.0.lock();
        c.tok += tokens as u64;
        let now = c.tok;
        c.protect.retain(|_, u| *u > now);
        if let Some(m) = &mut c.mass {
            m.t += if m.unit { 1 } else { tokens as u64 };
        }
    }

    /// Keep the refinements of `keys` out of eviction for the next `tokens` tokens (they go
    /// last, after every unprotected entry). Prefill forecast and resume-time restore use it.
    pub fn protect(&self, keys: &[u32], tokens: u64) {
        let mut c = self.cache.0.lock();
        let until = c.tok + tokens;
        for &k in keys {
            let u = c.protect.entry(k).or_insert(0);
            *u = (*u).max(until);
        }
    }

    /// Keys currently protected from eviction.
    pub fn protected(&self) -> usize {
        let c = self.cache.0.lock();
        c.protect.values().filter(|&&u| u > c.tok).count()
    }

    /// Pin the refinements of `keys` in RAM outside the cache, for good (technique 9's floor):
    /// they read as always ready and never count against the cache capacity. Reads blocking.
    /// Returns how many were newly pinned.
    pub fn pin(&mut self, keys: &[u32]) -> usize {
        let mut n = 0;
        for &k in keys {
            if self.pinned.contains_key(&k) {
                continue;
            }
            let (l, e) = (k as usize / self.experts, k as usize % self.experts);
            if let Some(b) = self.read_private(l, e) {
                // drop a cached copy so it doesn't hold a second slot
                self.cache.0.lock().map.remove(&k);
                self.pinned.insert(k, Arc::new(b));
                n += 1;
            }
        }
        n
    }

    /// Bytes of refinements pinned outside the cache.
    pub fn pinned_bytes(&self) -> usize {
        self.pinned.len() * self.low_rec
    }

    /// Sum of squared group scales over an expert's base planes: proportional to the error of
    /// running it on its base plane (the dropped low code is about 1.1 scale steps off on
    /// average), so a per-expert sensitivity proxy that needs no calibration pass.
    pub fn base_error_energy(&self, l: usize, e: usize) -> f64 {
        use crate::quant::BASE_GROUP;
        // a group starts with its scale; an interleaved one with the scales of 16 rows
        let n = if self.panels() { crate::panel::ROWS } else { 1 };
        self.base(l, e)
            .chunks_exact(n * BASE_GROUP)
            .flat_map(|g| g[..2 * n].chunks_exact(2))
            .map(|g| {
                let s = half::f16::from_le_bytes([g[0], g[1]]).to_f32() as f64;
                s * s
            })
            .sum()
    }

    /// Up to `n` experts not in the cache whose mass beats the lightest evictable entry (or any
    /// expert while the cache has free slots), heaviest first: candidates for proactive reads.
    pub fn hot_missing(&self, n: usize) -> Vec<(usize, usize)> {
        let c = self.cache.0.lock();
        let Some(m) = &c.mass else { return Vec::new() };
        if n == 0 || c.cap_slots == 0 {
            return Vec::new();
        }
        let floor = if c.used() < c.cap_slots {
            0.0
        } else {
            c.map
                .iter()
                .filter(|(_, e)| e.evictable())
                .map(|(k, _)| m.at(*k as usize))
                .fold(f32::INFINITY, f32::min)
        };
        let mut cand: Vec<(f32, usize)> = (0..m.d.len())
            .filter(|k| !c.map.contains_key(&(*k as u32)))
            .map(|k| (m.at(k), k))
            .filter(|&(v, _)| v > floor && v > 0.0)
            .collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        cand.into_iter()
            .take(n)
            .map(|(_, k)| (k / self.experts, k % self.experts))
            .collect()
    }
    /// Current cache capacity in bytes (a whole number of records, or of bundles).
    pub fn capacity(&self) -> usize {
        self.cache.0.lock().cap_slots * self.unit
    }
    /// Records with planes in the cache (complete or partial).
    pub fn resident(&self) -> usize {
        let c = self.cache.0.lock();
        c.map.values().filter(|e| e.n > 0).count()
    }
    /// Records being read.
    pub fn loading(&self) -> usize {
        let c = self.cache.0.lock();
        c.map.values().filter(|e| e.loading()).count()
    }
    /// Wait until no reads are in flight (used by benchmarks between phases).
    pub fn drain(&self) {
        let mut c = self.cache.0.lock();
        while c.map.values().any(|e| e.loading()) {
            self.cache.1.wait(&mut c);
        }
    }
    /// Wait for in-flight reads, then empty the cache.
    pub fn clear(&self) {
        self.drain();
        let mut c = self.cache.0.lock();
        c.map.clear();
    }
}

impl Drop for ExpertStore {
    fn drop(&mut self) {
        self.save_uses();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinking_returns_recycled_and_evicted_buffers() {
        let mut cache = Cache {
            map: HashMap::from([(
                0,
                Entry {
                    buf: Some(Arc::new(AlignedBuf::new(4096))),
                    n: 1,
                    to: 1,
                    last: 1,
                },
            )]),
            cap_slots: 0,
            clock: 1,
            free: vec![AlignedBuf::new(4096)],
            mass: None,
            tok: 0,
            rec: 4096,
            protect: HashMap::new(),
            on_evict: None,
        };
        assert!(cache.make_room(0, &StoreStats::default(), None));
        assert_eq!(cache.used(), 0);
        assert!(cache.free.is_empty());
    }
}
