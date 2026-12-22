// SPDX-License-Identifier: AGPL-3.0-only
//! Several agents (sessions) sharing one model, with pause-driven memory lending: when an agent
//! pauses (for example while it waits on a tool call) its KV cache is written once to SSD and the
//! RAM it held is lent to the refinement cache. On resume the cache shrinks back first, then the
//! KV is read back. A guard fraction of each lent reservation is held back so a burst of resumes
//! cannot overrun the budget.

use crate::kv::{KvMode, Snapshot};
use crate::model::{Model, Session};
use anyhow::{Context, Result};
use std::path::PathBuf;

/// One agent's session and pause state.
pub struct Agent {
    /// The agent's session (KV cache and tokens).
    pub sess: Session,
    /// The agent is paused and not decoding.
    pub paused: bool,
    /// its KV cache is on SSD (paused with lending on)
    pub spilled: bool,
    /// its working set when it paused (heaviest expert records first), for resume-time restore
    pub ws: Vec<u32>,
    /// paused, but its KV is already back in RAM ([`Engine::prefetch_kv`]); not lending
    pub kv_ready: bool,
    /// a background read of its spilled KV, started before the tool is expected back
    pub kv_pending: Option<std::thread::JoinHandle<Result<Snapshot>>>,
    /// running estimate of its pause length in engine steps (0: no pause seen yet)
    pub pause_est: f64,
    /// [`Engine::clock`] when it last paused
    pub paused_at: u64,
}

/// Totals for pause, spill and restore.
#[derive(Default, Debug, Clone)]
pub struct LendStats {
    /// Pauses of agents that were active.
    pub pauses: u64,
    /// Private KV bytes written to spill files.
    pub spill_bytes: u64,
    /// Private KV bytes read back from spill files.
    pub restore_bytes: u64,
    /// Seconds spent writing spill files.
    pub spill_s: f64,
    /// Seconds spent reading spill files.
    pub restore_s: f64,
    /// Refinement reads queued by resume-time restore (technique 7).
    pub ws_restore_reads: u64,
    /// Pauses that kept their KV in RAM because they were predicted too short to lend.
    pub lend_skipped: u64,
    /// Seconds resumes waited for a KV restore (all of it without prefetch, the rest with).
    pub resume_wait_s: f64,
    /// Longest single resume wait, seconds.
    pub resume_wait_max_s: f64,
    /// KV snapshots read back ahead of an agent's return ([`Engine::prefetch_kv`]).
    pub kv_prefetches: u64,
}

/// A model shared by several agents under one RAM budget.
pub struct Engine {
    /// The shared model.
    pub model: Model,
    /// The agents, indexed by the `i` passed to [`Engine::pause`] and [`Engine::resume`].
    pub agents: Vec<Agent>,
    /// total RAM budget for the engine (bytes)
    pub budget: usize,
    /// RAM held back for buffers and the runtime
    pub runtime_reserve: usize,
    /// KV reservation per active agent (context length x bytes per token)
    pub kv_reserve: usize,
    /// Lend paused agents' KV reservations to the refinement cache.
    pub lending: bool,
    /// fraction of a paused agent's reservation that is NOT lent
    pub guard: f64,
    /// Directory for spill files (`agent{i}.kv`).
    pub spill_dir: PathBuf,
    /// Pause and spill totals.
    pub stats: LendStats,
    /// Resume-time restore (technique 7): how many of a paused agent's heaviest refinements
    /// [`Engine::prepare_resume`] reads back before it resumes. 0: off.
    pub restore_slots: usize,
    /// How many engine tokens restored refinements stay protected from eviction.
    pub restore_protect: u64,
    /// Charge each agent the KV pages it holds (plus the page its next token needs) instead of a
    /// fixed `kv_reserve`, so the refinement cache gets the RAM short sessions do not use, and
    /// shrinks as sessions grow. Call [`Engine::rebalance`] after each step.
    pub kv_used: bool,
    /// Keep an agent's spill file after it resumes, so its next pause appends only the KV
    /// positions added since (an incremental checkpoint) instead of writing the whole KV again.
    pub incremental_spill: bool,
    /// [`Engine::prefetch_kv`] reads the KV in a background thread instead of blocking the
    /// engine; the resume waits only for what is left of the read.
    pub kv_async: bool,
    /// Adaptive lending: lend a pause's KV only if the agent's past pauses average at least
    /// this many steps; shorter pauses keep their KV in RAM (no spill, no restore). 0: always
    /// lend (the fixed policy).
    pub lend_min_pause: f64,
    /// Engine step counter, advanced by the caller (for pause-length estimates).
    pub clock: u64,
}

impl Engine {
    /// Create `n_agents` sessions and size the refinement cache from the RAM budget.
    ///
    /// The budget must cover dense and base weights, the runtime reserve, and all
    /// agents' KV reservations at `ctx` tokens. Equality leaves no cache initially.
    /// These are planning estimates. Allocator overhead, live buffers and sessions
    /// that grow past `ctx` can raise process memory above this budget.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: Model,
        n_agents: usize,
        kv: KvMode,
        ctx: usize,
        budget: usize,
        runtime_reserve: usize,
        lending: bool,
        guard: f64,
        spill_dir: PathBuf,
    ) -> Result<Self> {
        anyhow::ensure!(n_agents > 0, "the engine needs at least one agent");
        anyhow::ensure!(
            (0.0..=1.0).contains(&guard),
            "guard must be between 0 and 1"
        );
        let kv_dim = model
            .cfg
            .kv_heads
            .checked_mul(model.cfg.head_dim)
            .context("KV dimension overflows")?;
        let kv_reserve = kv
            .checked_bytes_per_token(model.cfg.layers, kv_dim)
            .and_then(|bytes| bytes.checked_mul(ctx))
            .context("per-agent KV reservation overflows")?;
        let minimum = kv_reserve
            .checked_mul(n_agents)
            .and_then(|n| n.checked_add(model.dense_bytes()))
            .and_then(|n| n.checked_add(model.store.base_bytes_total()))
            .and_then(|n| n.checked_add(runtime_reserve))
            .context("minimum RAM budget overflows")?;
        anyhow::ensure!(
            budget >= minimum,
            "RAM budget of {budget} bytes is below the required minimum of {minimum} bytes"
        );
        prepare_spill_dir(&spill_dir)?;
        let agents: Vec<Agent> = (0..n_agents)
            .map(|_| Agent {
                sess: model.new_session(kv),
                paused: false,
                spilled: false,
                ws: Vec::new(),
                kv_ready: false,
                kv_pending: None,
                pause_est: 0.0,
                paused_at: 0,
            })
            .collect();
        let e = Self {
            model,
            agents,
            budget,
            runtime_reserve,
            kv_reserve,
            lending,
            guard,
            spill_dir,
            stats: LendStats::default(),
            restore_slots: 0,
            restore_protect: 64,
            kv_used: false,
            incremental_spill: true,
            kv_async: false,
            lend_min_pause: 0.0,
            clock: 0,
        };
        let cap = e.cache_capacity();
        e.model.store.set_capacity(cap);
        Ok(e)
    }

    /// RAM left for refinement planes under the current pause state.
    pub fn cache_capacity(&self) -> usize {
        self.capacity_with(None)
    }

    fn fixed_bytes(&self) -> usize {
        self.model.dense_bytes()
            + self.model.store.base_bytes_total()
            + self.model.store.pinned_bytes()
            + self.runtime_reserve
    }

    /// KV bytes charged for agent `i`, as if it were about to run `extra` more tokens.
    fn kv_charge(&self, i: usize, extra: usize) -> f64 {
        let a = &self.agents[i];
        let full = if self.kv_used {
            a.sess.kv.bytes_with(extra.max(1)) as f64
        } else {
            self.kv_reserve as f64
        };
        // a lent reservation (KV on SSD) holds back only the guard, until its restore starts
        if a.paused && a.spilled && a.kv_pending.is_none() {
            (full * self.guard).ceil().min(full)
        } else {
            full
        }
    }

    /// Cache capacity with agent `grow.0` charged for `grow.1` more tokens.
    fn capacity_with(&self, grow: Option<(usize, usize)>) -> usize {
        let kv: f64 = (0..self.agents.len())
            .map(|i| match grow {
                Some((g, extra)) if g == i => self.kv_charge(i, extra),
                _ => self.kv_charge(i, 1),
            })
            .sum();
        self.budget.saturating_sub(self.fixed_bytes() + kv as usize)
    }

    /// Re-size the refinement cache to what the agents' KV leaves (needed with `kv_used` after
    /// every step, because the KV grows a page at a time; a no-op change otherwise).
    pub fn rebalance(&mut self) {
        let cap = self.cache_capacity();
        self.model.store.set_capacity(cap);
    }

    /// Make room in the budget for agent `i` to run `extra` more tokens (a tool result's
    /// prefill), shrinking the cache first. Returns false, changing nothing, if its KV would not
    /// fit even with an empty cache: the caller should hold the agent back (backpressure).
    pub fn reserve_for(&mut self, i: usize, extra: usize) -> bool {
        let kv: f64 = (0..self.agents.len())
            .map(|j| self.kv_charge(j, if j == i { extra } else { 1 }))
            .sum();
        if self.fixed_bytes() + kv as usize > self.budget {
            return false;
        }
        let cap = self.capacity_with(Some((i, extra)));
        self.model.store.set_capacity(cap);
        true
    }

    fn spill_path(&self, i: usize) -> PathBuf {
        self.spill_dir.join(format!("agent{i}.kv"))
    }

    /// Pause agent `i`: with lending on, write its KV to SSD and lend its RAM to the cache.
    pub fn pause(&mut self, i: usize) -> Result<()> {
        if self.agents[i].paused {
            return Ok(());
        }
        self.agents[i].kv_ready = false;
        if self.restore_slots > 0 {
            self.agents[i].ws = self.agents[i].sess.working_set(self.restore_slots);
        }
        let a = &self.agents[i];
        let short =
            self.lend_min_pause > 0.0 && a.pause_est > 0.0 && a.pause_est < self.lend_min_pause;
        if self.lending && short {
            self.stats.lend_skipped += 1;
        }
        self.agents[i].paused_at = self.clock;
        if self.lending && !short {
            let p = self.spill_path(i);
            let t = std::time::Instant::now();
            let n = self.agents[i].sess.kv.spill(&p, self.incremental_spill)?;
            self.stats.spill_s += t.elapsed().as_secs_f64();
            self.stats.spill_bytes += n as u64;
            self.agents[i].spilled = true;
        }
        self.agents[i].paused = true;
        self.stats.pauses += 1;
        let cap = self.cache_capacity();
        self.model.store.set_capacity(cap);
        Ok(())
    }

    /// Resume-time restore (technique 7): while agent `i` still waits on its tool, queue reads
    /// for the refinements it used most before it paused, and protect them for a while, so its
    /// first decode tokens after the tool returns find them in RAM. Call it a little before the
    /// tool is expected back; the reads use the otherwise idle SSD. Returns reads queued.
    pub fn prepare_resume(&mut self, i: usize) -> usize {
        if !self.agents[i].paused || self.agents[i].ws.is_empty() {
            return 0;
        }
        let ws = std::mem::take(&mut self.agents[i].ws);
        // the cache shrinks back when the agent resumes: restore at most half of what fits then
        let after = self.cache_capacity_if_active(i) / self.model.store.low_rec.max(1);
        let store = &self.model.store;
        let keys: Vec<u32> = ws.into_iter().take(after / 2).collect();
        store.protect(&keys, self.restore_protect);
        let mut n = 0;
        for &k in &keys {
            let (l, e) = (k as usize / store.experts, k as usize % store.experts);
            if store.request(l, e) {
                n += 1;
            }
        }
        self.stats.ws_restore_reads += n as u64;
        n
    }

    fn cache_capacity_if_active(&mut self, i: usize) -> usize {
        let was = self.agents[i].paused;
        self.agents[i].paused = false;
        let c = self.cache_capacity();
        self.agents[i].paused = was;
        c
    }

    /// Deadline-aware KV restore: read paused agent `i`'s KV back now, ahead of its expected
    /// return, so the read is off the critical path when the tool returns. Lending to the cache
    /// ends here (the cache shrinks first, as on resume); the agent stays paused. Returns the
    /// bytes read (0 if nothing was spilled, or with `kv_async`, where the read runs in the
    /// background and [`Engine::resume`] installs it). Optional refinement reads wait while the
    /// KV is read.
    pub fn prefetch_kv(&mut self, i: usize) -> Result<usize> {
        if !self.agents[i].paused || !self.agents[i].spilled || self.agents[i].kv_pending.is_some()
        {
            return Ok(0);
        }
        if self.kv_async {
            // charge the KV again (the cache shrinks now, while the tool still runs), then read
            // it in a background thread with optional refinement reads held back; the resume
            // installs it
            let shape = self.agents[i].sess.kv.shape();
            let p = self.spill_path(i);
            let guard = self.model.store.hold_optional();
            self.agents[i].kv_pending = Some(std::thread::spawn(move || {
                let _g = guard;
                shape.read(&p)
            }));
            self.stats.kv_prefetches += 1;
            let cap = self.cache_capacity();
            self.model.store.set_capacity(cap);
            return Ok(0);
        }
        let cap = self.cache_capacity_if_active(i);
        self.model.store.set_capacity(cap);
        let p = self.spill_path(i);
        let t = std::time::Instant::now();
        let r = {
            let _g = self.model.store.hold_optional();
            self.agents[i].sess.kv.restore(&p)
        };
        let n = match r {
            Ok(n) => n,
            Err(err) => {
                // still lent: give the RAM back to the cache
                self.model.store.set_capacity(self.cache_capacity());
                return Err(err);
            }
        };
        self.stats.restore_s += t.elapsed().as_secs_f64();
        self.stats.restore_bytes += n as u64;
        self.stats.kv_prefetches += 1;
        self.agents[i].spilled = false;
        self.agents[i].kv_ready = true;
        if !self.incremental_spill {
            std::fs::remove_file(&p).ok();
        }
        Ok(n)
    }

    /// Resume agent `i`: shrink the cache first, then read its KV back.
    /// If the read fails the agent stays paused and can retry the same snapshot.
    pub fn resume(&mut self, i: usize) -> Result<()> {
        if !self.agents[i].paused {
            return Ok(());
        }
        let len = self.clock.saturating_sub(self.agents[i].paused_at) as f64;
        let a = &mut self.agents[i];
        a.pause_est = if a.pause_est == 0.0 {
            len
        } else {
            0.5 * a.pause_est + 0.5 * len
        };
        self.agents[i].paused = false;
        self.agents[i].kv_ready = false;
        // shrink the cache before the KV comes back
        let cap = self.cache_capacity();
        self.model.store.set_capacity(cap);
        if self.agents[i].spilled {
            let p = self.spill_path(i);
            let t = std::time::Instant::now();
            let r = match self.agents[i].kv_pending.take() {
                Some(h) => match h.join() {
                    Ok(Ok(snap)) => Ok(self.agents[i].sess.kv.install(snap)),
                    Ok(Err(e)) => Err(e),
                    Err(_) => Err(anyhow::anyhow!("KV restore thread panicked")),
                },
                None => {
                    let _g = self.model.store.hold_optional();
                    self.agents[i].sess.kv.restore(&p)
                }
            };
            let n = match r {
                Ok(n) => n,
                Err(err) => {
                    // Restore commits KV only after reading the whole snapshot, so a retry
                    // reads the same file again.
                    self.agents[i].paused = true;
                    self.model.store.set_capacity(self.cache_capacity());
                    return Err(err);
                }
            };
            let w = t.elapsed().as_secs_f64();
            self.stats.resume_wait_s += w;
            self.stats.resume_wait_max_s = self.stats.resume_wait_max_s.max(w);
            self.stats.restore_s += w;
            self.stats.restore_bytes += n as u64;
            self.agents[i].spilled = false;
            if !self.incremental_spill {
                std::fs::remove_file(&p).ok();
            }
        }
        Ok(())
    }

    /// Drop paused agent `i`'s KV without reading it back, because its conversation will not
    /// continue (`tidal serve` evicts a parked session this way). Deletes the spill file and
    /// takes the lent RAM back from the cache. The session itself is left as it is: replace it
    /// before using the agent again.
    pub fn discard(&mut self, i: usize) {
        if !self.agents[i].paused {
            return;
        }
        // an incremental spill file can outlive the spill that wrote it: always delete it
        std::fs::remove_file(self.spill_path(i)).ok();
        let a = &mut self.agents[i];
        a.kv_pending = None;
        a.paused = false;
        a.spilled = false;
        a.kv_ready = false;
        a.ws.clear();
        let cap = self.cache_capacity();
        self.model.store.set_capacity(cap);
    }
}

impl Drop for Engine {
    /// Remove the spill files incremental spilling keeps between pauses.
    fn drop(&mut self) {
        for i in 0..self.agents.len() {
            std::fs::remove_file(self.spill_path(i)).ok();
        }
    }
}

/// Create the spill directory if needed (private to the user on Unix) and refuse one that other
/// users could write to: KV snapshots hold prompt data, and a writable shared directory would
/// let another user read them or swap them between spill and restore.
fn prepare_spill_dir(dir: &std::path::Path) -> Result<()> {
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        b.mode(0o700);
        b.create(dir)
            .with_context(|| format!("create spill directory {}", dir.display()))?;
        let m = std::fs::metadata(dir)?;
        // SAFETY: geteuid has no preconditions and cannot fail.
        let me = unsafe { libc::geteuid() };
        anyhow::ensure!(
            m.is_dir() && m.uid() == me && m.permissions().mode() & 0o022 == 0,
            "spill directory {} must be a directory you own that others cannot write to; \
             pass another --spill-dir",
            dir.display()
        );
    }
    #[cfg(not(unix))]
    b.create(dir)
        .with_context(|| format!("create spill directory {}", dir.display()))?;
    Ok(())
}
