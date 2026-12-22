// SPDX-License-Identifier: AGPL-3.0-only
//! Expert store: base planes pinned in RAM, low (refinement) planes read from SSD into a bounded
//! cache by background reader threads. Callers never wait for a read in decode: they ask whether a
//! refinement is ready, and if not they may queue one (subject to the per-token budget) and carry
//! on with the base plane. Prefill can fetch blocking.
//!
//! The cache capacity can change at run time (memory lending): shrinking evicts least recently
//! used entries; entries still loading are dropped when their read completes.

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

enum Entry {
    /// a reader thread owns the read; the entry already counts against capacity
    Loading,
    /// planes in RAM; `last` is the LRU clock of the latest use
    Ready { buf: Arc<AlignedBuf>, last: u64 },
}

/// A queued read: (record key, urgent). Urgent reads are blocking fetches someone waits on.
type ReadReq = (u32, bool);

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

/// Keyed by `layer * experts + expert`; capacity is counted in records, not bytes.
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
    /// keys protected from eviction until the token clock passes the value (forecast, restore)
    protect: HashMap<u32, u64>,
}

impl Cache {
    fn used(&self) -> usize {
        self.map.len()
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
                .filter_map(|(k, e)| match e {
                    Entry::Ready { last, buf } if Arc::strong_count(buf) == 1 => {
                        // protected entries go last, whatever their rank
                        let prot = self.protect.get(k).is_some_and(|&u| u > self.tok);
                        Some(((prot, self.rank(*k, *last)), *k))
                    }
                    _ => None,
                })
                .min_by(|a, b| {
                    let ((pa, (ma, la)), (pb, (mb, lb))) = (a.0, b.0);
                    pa.cmp(&pb).then(ma.total_cmp(&mb)).then(la.cmp(&lb))
                })
                .map(|((_, r), k)| (r, k));
            match victim {
                Some(((m, _), _)) if floor.is_some_and(|f| m >= f) => return false,
                Some((_, k)) => {
                    if let Some(Entry::Ready { buf, .. }) = self.map.remove(&k) {
                        if let Ok(b) = Arc::try_unwrap(buf) {
                            // Only recycle a buffer for a replacement, never for a shrink.
                            if self.used() < self.cap_slots && self.free.len() < 8 {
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
    base: AlignedBuf,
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
}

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
        )
    }

    fn open_range(
        dir: &Path,
        meta: &PackMeta,
        held: std::ops::Range<usize>,
        cache_bytes: usize,
        readers: usize,
        try_direct: bool,
        magnitude_io: bool,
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
        let mut f = std::fs::File::open(dir.join("base.bin")).context("open base.bin")?;
        let have = f.metadata()?.len() as usize;
        anyhow::ensure!(have == want, "base.bin is {have} bytes, expected {want}");
        // layer-major records: a stage reads one contiguous slice
        let lb = cfg.experts * meta.base_rec;
        let base_len = held.len() * lb;
        let mut base = AlignedBuf::new(base_len);
        f.seek(SeekFrom::Start((held.start * lb) as u64))?;
        f.read_exact(&mut base.as_mut_slice()[..base_len])
            .context("read base.bin")?;
        let dims = (cfg.hidden, cfg.inter);
        let panels = Arc::new(AtomicBool::new(false));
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
        let cache = Arc::new((
            Mutex::new(Cache {
                map: HashMap::new(),
                cap_slots: cache_bytes / meta.low_rec,
                clock: 0,
                free: Vec::new(),
                mass: None,
                tok: 0,
                protect: HashMap::new(),
            }),
            Condvar::new(),
        ));
        let stats = Arc::new(StoreStats::default());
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
                while let Ok((key, urgent)) = rx.recv() {
                    let mut buf = {
                        let mut c = cache.0.lock();
                        c.free.pop().unwrap_or_else(|| AlignedBuf::new(rec))
                    };
                    let t = std::time::Instant::now();
                    let ok = match file.read(buf.as_mut_slice(), key as u64 * rec as u64, urgent) {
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
                    stats.bytes_read.fetch_add(rec as u64, Relaxed);
                    let mut c = cache.0.lock();
                    let still_wanted = matches!(c.map.get(&key), Some(Entry::Loading));
                    // the cache may have shrunk while this read was in flight (memory lending);
                    // `used()` counts this entry, so keep it only if it still fits
                    let fits = c.used() <= c.cap_slots;
                    if ok && still_wanted && fits {
                        c.clock += 1;
                        let last = c.clock;
                        c.map.insert(
                            key,
                            Entry::Ready {
                                buf: Arc::new(buf),
                                last,
                            },
                        );
                    } else {
                        if still_wanted {
                            c.map.remove(&key);
                        }
                        stats.dropped_loads.fetch_add(1, Relaxed);
                    }
                    drop(c);
                    cache.1.notify_all();
                }
            });
        }
        Ok(Self {
            layers: cfg.layers,
            experts: cfg.experts,
            base_rec: meta.base_rec,
            low_rec: meta.low_rec,
            low_payload: meta.low_payload,
            held,
            base,
            base_len,
            dims,
            panels,
            cache,
            tx,
            stats,
            direct,
            file,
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
    /// false, changing nothing, if the experts' shape has no interleaved form.
    pub fn use_panels(&mut self, on: bool) -> bool {
        let (h, i) = self.dims;
        if on == self.panels() {
            return true;
        }
        if !crate::panel::fits(h, i) {
            return false;
        }
        self.clear();
        let pinned: Vec<u32> = self.pinned.drain().map(|(k, _)| k).collect();
        use rayon::prelude::*;
        self.base.as_mut_slice()[..self.base_len]
            .par_chunks_exact_mut(self.base_rec)
            .for_each(|r| crate::panel::expert_base(r, h, i, on));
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
    /// Name of the SSD reader in use.
    pub fn io_name(&self) -> &'static str {
        self.file.name()
    }
    /// Bytes of base planes held in RAM.
    pub fn base_bytes_total(&self) -> usize {
        self.base_len
    }

    /// The refinement planes if they are already in RAM (marks them recently used).
    pub fn try_low(&self, l: usize, e: usize) -> Option<Arc<AlignedBuf>> {
        let k = self.key(l, e);
        if let Some(b) = self.pinned.get(&k) {
            return Some(b.clone());
        }
        let mut c = self.cache.0.lock();
        c.clock += 1;
        let now = c.clock;
        match c.map.get_mut(&k) {
            Some(Entry::Ready { buf, last }) => {
                *last = now;
                Some(buf.clone())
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
            while matches!(c.map.get(&self.key(l, e)), Some(Entry::Loading)) {
                if self.cache.1.wait_until(&mut c, until).timed_out() {
                    break;
                }
            }
        }
        self.try_low(l, e)
    }

    /// Cache state of an expert's low planes: 0 absent, 1 loading, 2 ready.
    pub fn state(&self, l: usize, e: usize) -> u8 {
        if self.pinned.contains_key(&self.key(l, e)) {
            return 2;
        }
        let c = self.cache.0.lock();
        match c.map.get(&self.key(l, e)) {
            None => 0,
            Some(Entry::Loading) => 1,
            Some(Entry::Ready { .. }) => 2,
        }
    }

    /// Queue an asynchronous read. Returns true if a new read was issued; false if the planes
    /// are already cached or loading, or no room could be made.
    pub fn request(&self, l: usize, e: usize) -> bool {
        self.request_with(l, e, false)
    }

    /// Like `request`, but with mass tracking on, only evicts entries lighter than this expert
    /// (for speculative reads, so they never push out a heavier refinement).
    pub fn request_if_heavier(&self, l: usize, e: usize) -> bool {
        self.request_with(l, e, true)
    }

    fn request_with(&self, l: usize, e: usize, admission: bool) -> bool {
        let k = self.key(l, e);
        if self.pinned.contains_key(&k) {
            return false;
        }
        let mut c = self.cache.0.lock();
        if c.map.contains_key(&k) {
            return false;
        }
        let screened = admission || c.mass.as_ref().is_some_and(|m| m.screen);
        let incoming = if screened { Some(k) } else { None };
        if c.cap_slots == 0 {
            return false;
        }
        if !c.make_room(1, &self.stats, incoming) {
            if screened && !admission {
                self.stats.refused.fetch_add(1, Relaxed);
            }
            return false;
        }
        c.map.insert(k, Entry::Loading);
        drop(c);
        let _ = self.tx.send((k, false));
        true
    }

    /// Fetch the refinement planes, waiting for the read if needed (prefill and exact mode).
    /// With no room in the cache the planes are read into a private buffer instead. Returns
    /// None only if the read fails.
    pub fn fetch_blocking(&self, l: usize, e: usize) -> Option<Arc<AlignedBuf>> {
        let k = self.key(l, e);
        if let Some(b) = self.pinned.get(&k) {
            return Some(b.clone());
        }
        let mut issued = false;
        loop {
            {
                let mut c = self.cache.0.lock();
                c.clock += 1;
                let now = c.clock;
                match c.map.get_mut(&k) {
                    Some(Entry::Ready { buf, last }) => {
                        *last = now;
                        return Some(buf.clone());
                    }
                    Some(Entry::Loading) => {
                        self.cache.1.wait(&mut c);
                        continue;
                    }
                    None => {
                        if issued {
                            // our read finished but its entry is gone (evicted by a shrink, or the
                            // read failed): read privately; this fetch was already counted
                            drop(c);
                            return self.read_private(l, e).map(Arc::new);
                        }
                        self.stats.blocking_fetches.fetch_add(1, Relaxed);
                        if c.cap_slots == 0 || !c.make_room(1, &self.stats, None) {
                            // no room in the cache: read straight into a private buffer
                            drop(c);
                            return self.read_private(l, e).map(Arc::new);
                        }
                        c.map.insert(k, Entry::Loading);
                        issued = true;
                    }
                }
            }
            let _ = self.tx.send((k, true));
        }
    }

    /// Read an expert's low planes into a buffer outside the cache. The caller counts the fetch.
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
        if self.panels() {
            crate::panel::expert_low(buf.as_mut_slice(), self.dims.0, self.dims.1);
        }
        Some(buf)
    }

    /// Change the cache capacity (bytes). Shrinking evicts LRU ready entries.
    pub fn set_capacity(&self, bytes: usize) {
        let mut c = self.cache.0.lock();
        c.cap_slots = bytes / self.low_rec;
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
                .filter_map(|(k, e)| match e {
                    Entry::Ready { buf, .. } if Arc::strong_count(buf) == 1 => {
                        Some(m.at(*k as usize))
                    }
                    _ => None,
                })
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
    /// Current cache capacity in bytes (a whole number of records).
    pub fn capacity(&self) -> usize {
        self.cache.0.lock().cap_slots * self.low_rec
    }
    /// Records ready in the cache.
    pub fn resident(&self) -> usize {
        let c = self.cache.0.lock();
        c.map
            .values()
            .filter(|e| matches!(e, Entry::Ready { .. }))
            .count()
    }
    /// Records being read.
    pub fn loading(&self) -> usize {
        let c = self.cache.0.lock();
        c.map
            .values()
            .filter(|e| matches!(e, Entry::Loading))
            .count()
    }
    /// Wait until no reads are in flight (used by benchmarks between phases).
    pub fn drain(&self) {
        let mut c = self.cache.0.lock();
        while c.map.values().any(|e| matches!(e, Entry::Loading)) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinking_returns_recycled_and_evicted_buffers() {
        let mut cache = Cache {
            map: HashMap::from([(
                0,
                Entry::Ready {
                    buf: Arc::new(AlignedBuf::new(4096)),
                    last: 1,
                },
            )]),
            cap_slots: 0,
            clock: 1,
            free: vec![AlignedBuf::new(4096)],
            mass: None,
            tok: 0,
            protect: HashMap::new(),
        };
        assert!(cache.make_room(0, &StoreStats::default(), None));
        assert_eq!(cache.used(), 0);
        assert!(cache.free.is_empty());
    }
}
