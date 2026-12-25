// SPDX-License-Identifier: AGPL-3.0-only
//! Tidal's refinement policy. For every forward pass one [`Pass`] takes the router's choices,
//! layer by layer, and decides which experts run refined and which refinements are read, within
//! the pass's SSD budget; it also keeps the counters and each session's working set. The CPU
//! (`Model::moe`) and the GPU graph (`Model::graph_account`) both go through it, so the rules
//! for ranking, pricing, charging and counting are written once.

use crate::dio::AlignedBuf;
use crate::model::{Model, ModelStats, Precision, RefineRank, RunOpts, Session, WS_HALF_LIFE};
use crate::profile::Profile;
use crate::store::ExpertStore;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// One token's use of an expert: (token index in the batch, gate weight, rank among that
/// token's chosen experts, 0 = refined first).
pub(crate) type ExpertUse = (usize, f32, usize);

/// Refinement planes an expert runs with, and how many channel bundles they cover (all of them
/// for a complete record).
pub(crate) type Planes = (Arc<AlignedBuf>, usize);

/// Expert uses of a pass, added to [`ModelStats`] when it ends.
#[derive(Default)]
struct Tally {
    all: u64,
    all_refined: u64,
    cand: u64,
    cand_refined: u64,
    cand_partial: u64,
    cand_bundles: u64,
    /// per layer: candidate uses, and those with any refinement
    layer: Vec<(u64, u64)>,
    /// per session: candidate uses, and those refined
    sess: Vec<(u64, u64)>,
}

/// The refinement decisions of one forward pass.
pub(crate) struct Pass<'a> {
    pub opts: &'a RunOpts,
    /// decode precision and budget rules, or prefill's
    pub decode: bool,
    store: &'a ExpertStore,
    stats: &'a ModelStats,
    /// error scores, if candidates are ranked by them
    scores: Option<&'a Profile>,
    /// rate control's state, if it applies to this pass
    rate: Option<&'a parking_lot::Mutex<RateState>>,
    /// session of each token in the batch
    sess: Vec<usize>,
    /// budget bucket of each token (all 0 when the budget is pooled)
    bucket: Vec<usize>,
    /// SSD bytes still allowed per bucket
    budget: Vec<usize>,
    /// SSD bytes allowed at the start
    granted: usize,
    /// channel bundles per read, 0 for whole records
    bundles: usize,
    /// rate control: the value a read must reach to be queued (0 when off)
    price: f64,
    /// sum and count of candidate values
    values: (f64, u64),
    /// gate mass per expert record, per session
    usage: Vec<HashMap<u32, f32>>,
    tally: Tally,
    /// experts per layer
    experts: usize,
    /// the GPU's split mode: whether it holds each expert of the layer being run and, after
    /// those, of the next (empty otherwise); those are neither run, read nor voted for here
    gpu_held: Vec<bool>,
}

impl<'a> Pass<'a> {
    /// A pass over `toks` (session index, token) of `ns` sessions.
    pub fn new(
        m: &'a Model,
        opts: &'a RunOpts,
        toks: &[(usize, u32)],
        ns: usize,
        decode: bool,
    ) -> Self {
        let sess: Vec<usize> = toks.iter().map(|t| t.0).collect();
        // the per-token SSD budget scales with the batch in decode; prefill gets one token's worth
        let total = if decode {
            opts.budget_bytes.saturating_mul(sess.len())
        } else {
            opts.budget_bytes
        };
        let tidal = opts.decode == Precision::Tidal;
        let split = decode && opts.priority.len() >= ns;
        // rate control: the pooled decode budget plus the reservoir, and this pass's price
        let rate = (decode && tidal && opts.rate_reservoir > 0.0 && !split).then_some(&m.rate);
        let (granted, price) = rate.map_or((total, 0.0), |r| {
            let r = r.lock();
            (r.allowance(total), r.lambda)
        });
        let (bucket, budget) = if split {
            // technique 6: split the batch's budget by the weights of the sessions in it
            let active: Vec<bool> = (0..ns).map(|s| sess.contains(&s)).collect();
            let w: Vec<f64> = opts.priority[..ns].iter().map(|&w| w as f64).collect();
            let shares = split_shares(&w, &active, opts.priority_floor as f64);
            let budget = shares.iter().map(|x| (total as f64 * x) as usize);
            (sess.clone(), budget.collect())
        } else {
            (vec![0; sess.len()], vec![granted])
        };
        #[cfg(feature = "gpu-any")]
        let whole = m.gpu.is_some(); // it takes complete records only
        #[cfg(not(feature = "gpu-any"))]
        let whole = false;
        Self {
            opts,
            decode,
            store: &m.store,
            stats: &m.stats,
            scores: match opts.refine_rank {
                RefineRank::Profile => m.profile.as_ref(),
                RefineRank::Gate => None,
            },
            rate,
            bucket,
            budget,
            granted,
            bundles: if m.store.bundles.is_some() && tidal && !whole {
                opts.bundle_reads
            } else {
                0
            },
            price,
            values: (0.0, 0),
            usage: vec![HashMap::new(); ns],
            tally: Tally {
                layer: vec![(0, 0); m.cfg.layers],
                sess: vec![(0, 0); ns],
                ..Default::default()
            },
            sess,
            experts: m.cfg.experts,
            gpu_held: Vec::new(),
        }
    }

    #[cfg(feature = "ggml-gpu")]
    /// A pass that reads nothing from the SSD, for history the GPU redoes; dropped without
    /// [`Pass::finish`], it counts nothing.
    pub fn quiet(m: &'a Model, opts: &'a RunOpts, ns: usize) -> Self {
        let mut p = Self::new(m, opts, &[], ns, false);
        p.budget = vec![0];
        p.granted = 0;
        p
    }

    #[cfg(feature = "ggml-gpu")]
    /// Run `f` with the pass's rows taken to be `n` rows of session `s` (the GPU's split mode
    /// runs one session's rows at a time).
    pub fn for_session<R>(&mut self, s: usize, n: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        let b = if self.budget.len() == 1 { 0 } else { s };
        let sess = std::mem::replace(&mut self.sess, vec![s; n]);
        let bucket = std::mem::replace(&mut self.bucket, vec![b; n]);
        let r = f(self);
        (self.sess, self.bucket) = (sess, bucket);
        r
    }

    #[cfg(feature = "ggml-gpu")]
    /// Set which experts the GPU holds (see `gpu_held`); empty: none.
    pub fn gpu_holds(&mut self, held: &[bool]) {
        self.gpu_held.clear();
        self.gpu_held.extend_from_slice(held);
    }

    /// Whether expert `e` of the layer being run runs here, not on the GPU.
    pub fn here(&self, e: usize) -> bool {
        self.gpu_held.get(e) != Some(&true)
    }

    /// Whether expert `e` of the next layer runs here, not on the GPU.
    pub fn here_next(&self, e: usize) -> bool {
        self.gpu_held.get(self.experts + e) != Some(&true)
    }

    /// Whether experts wait for their refinements (exact modes).
    pub fn blocking(&self) -> bool {
        self.opts.decode == Precision::Full || (!self.decode && self.opts.prefill_full)
    }

    /// Record the experts layer `l`'s router chose, given with their token, for the cache policy
    /// and the sessions' working sets.
    pub fn observe<'r>(
        &mut self,
        l: usize,
        routes: impl Iterator<Item = (usize, &'r Vec<(usize, f32)>)> + Clone,
    ) {
        // routes are sorted by gate weight; the frequency policy votes only for the top few
        let vote = self.store.vote_top();
        let votes = routes.clone().flat_map(|(_, r)| r.iter().take(vote));
        let gpu = &self.gpu_held;
        let here = |&(e, _): &(usize, f32)| gpu.get(e) != Some(&true);
        self.store.observe(l, votes.copied().filter(here));
        for (t, r) in routes {
            let u = &mut self.usage[self.sess[t]];
            for &(e, w) in r {
                *u.entry(self.store.key(l, e)).or_insert(0.0) += w;
            }
        }
    }

    /// What refining expert `e` is worth at gate weight `w`; rate control prices reads by it.
    fn value(&self, l: usize, e: usize, w: f32) -> f64 {
        (w * w * self.scores.map_or(1.0, |p| p.score(l, e))) as f64
    }

    /// A token's experts in the order they are refined: by gate, or by gate^2 * error score
    /// (PagedMoE's pre-I/O allocator). The first `refine_top` are the refinement candidates.
    fn ranked(&self, l: usize, route: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let mut v = route.to_vec();
        if let Some(p) = self.scores {
            let key = |&(e, w): &(usize, f32)| w * w * p.score(l, e);
            v.sort_by(|a, b| key(b).total_cmp(&key(a)));
        }
        v
    }

    /// The uses of each expert that layer `l`'s router chose; `routes[t]` are token `t`'s.
    pub fn by_expert(
        &self,
        l: usize,
        routes: &[Vec<(usize, f32)>],
    ) -> BTreeMap<usize, Vec<ExpertUse>> {
        let mut by_e: BTreeMap<usize, Vec<ExpertUse>> = BTreeMap::new();
        for (t, r) in routes.iter().enumerate() {
            for (rank, (e, w)) in self.ranked(l, r).into_iter().enumerate() {
                // an expert the GPU runs keeps its rank among the token's others
                if self.here(e) {
                    by_e.entry(e).or_default().push((t, w, rank));
                }
            }
        }
        by_e
    }

    /// Queue a read for an expert worth `value`, if that reaches the price and bucket `b` can
    /// pay. Returns whether a read was queued.
    fn want(&mut self, l: usize, e: usize, value: f64, b: usize) -> bool {
        let cost = match self.bundles {
            0 => self.store.low_rec,
            k => k.min(self.store.nb) * self.store.unit,
        };
        if value < self.price || self.budget[b] < cost {
            return false;
        }
        let got = match self.bundles {
            0 => self.store.request(l, e) as usize * cost,
            k => self.store.request_bundles(l, e, k),
        };
        self.budget[b] = self.budget[b].saturating_sub(got);
        if got > 0 {
            self.stats.issued.fetch_add(1, Relaxed);
        }
        got > 0
    }

    /// Lookahead: queue reads for the candidates among `predicted`, the experts each token will
    /// probably use in layer `l`.
    pub fn look_ahead(&mut self, l: usize, predicted: &[Vec<(usize, f32)>]) {
        for (t, r) in predicted.iter().enumerate() {
            let ranked = self
                .ranked(l, r)
                .into_iter()
                .filter(|&(e, _)| self.here_next(e));
            for (e, w) in ranked
                .collect::<Vec<_>>()
                .into_iter()
                .take(self.opts.refine_top)
            {
                if self.want(l, e, self.value(l, e, w), self.bucket[t]) {
                    self.stats.lookahead_issued.fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// The refinement expert `e` can run with now, never waiting; a candidate that lacks (part
    /// of) its refinement gets a read queued. Exact modes fetch theirs later: `None`.
    pub fn planes(&mut self, l: usize, e: usize, uses: &[ExpertUse]) -> Option<Planes> {
        if self.blocking() {
            if self.decode {
                // exact modes refine every use (a failed read is counted in the model's totals,
                // not here)
                for u in uses {
                    let c = &mut self.tally.sess[self.sess[u.0]];
                    *c = (c.0 + 1, c.1 + 1);
                }
            }
            return None;
        }
        let low = if !self.may_refine(uses) {
            None
        } else if self.bundles > 0 {
            self.store.try_low_partial(l, e)
        } else {
            self.store.try_low(l, e).map(|b| (b, self.store.nb))
        };
        let got = low.as_ref().map_or(0, |b| b.1);
        let cands = || uses.iter().filter(|u| u.2 < self.opts.refine_top);
        if self.opts.decode == Precision::Tidal && cands().next().is_some() {
            let v = cands().map(|u| self.value(l, e, u.1)).fold(0.0, f64::max);
            // charge the candidate token's bucket with the most budget left, so a waited-on
            // agent's share pays for experts it shares with others
            let b = cands()
                .map(|u| self.bucket[u.0])
                .max_by_key(|&b| self.budget[b]);
            self.values = (self.values.0 + v, self.values.1 + 1);
            if got < self.store.nb {
                self.want(l, e, v, b.unwrap());
            }
        }
        if self.decode {
            self.count(l, uses, got);
        }
        low
    }

    /// Whether the decode rule runs these uses refined if the planes are at hand.
    pub fn may_refine(&self, uses: &[ExpertUse]) -> bool {
        self.opts.decode == Precision::Tidal
            && (self.opts.use_resident || uses.iter().any(|u| u.2 < self.opts.refine_top))
    }

    /// Count decode uses of an expert that ran with `got` bundles of its refinement.
    fn count(&mut self, l: usize, uses: &[ExpertUse], got: usize) {
        let (t, full) = (&mut self.tally, got == self.store.nb);
        t.all += uses.len() as u64;
        t.all_refined += if full { uses.len() as u64 } else { 0 };
        for u in uses.iter().filter(|u| u.2 < self.opts.refine_top) {
            t.cand += 1;
            t.cand_bundles += got as u64;
            t.cand_refined += full as u64;
            t.cand_partial += (got > 0 && !full) as u64;
            t.layer[l].0 += 1;
            t.layer[l].1 += (got > 0) as u64;
            let s = &mut t.sess[self.sess[u.0]];
            *s = (s.0 + 1, s.1 + full as u64);
        }
    }

    /// Uses counted as unrefined ran refined after all: the planes came while the layer's other
    /// experts ran.
    pub fn count_late(&mut self, l: usize, uses: &[ExpertUse]) {
        if !self.decode {
            return;
        }
        let t = &mut self.tally;
        t.all_refined += uses.len() as u64;
        for u in uses.iter().filter(|u| u.2 < self.opts.refine_top) {
            t.cand_refined += 1;
            t.cand_bundles += self.store.nb as u64;
            t.layer[l].1 += 1;
            t.sess[self.sess[u.0]].1 += 1;
        }
    }

    /// The GPU ran token `t` in layer `l` with the experts in `route`, those in `refined` at
    /// 4 bits: queue reads for the candidates that were not, and count.
    #[cfg(feature = "ggml-gpu")]
    pub fn ran_on_gpu(&mut self, l: usize, t: usize, route: &[(usize, f32)], refined: &[bool]) {
        for (rank, (e, w)) in self.ranked(l, route).into_iter().enumerate() {
            if self.opts.decode == Precision::Tidal && rank < self.opts.refine_top {
                let v = self.value(l, e, w);
                self.values = (self.values.0 + v, self.values.1 + 1);
                if !refined[e] {
                    self.want(l, e, v, self.bucket[t]);
                }
            }
            if self.decode {
                let got = if refined[e] { self.store.nb } else { 0 };
                self.count(l, &[(t, w, rank)], got);
            }
        }
    }

    /// The GPU ran `tokens` through every layer with every expert refined, and which ones the
    /// router chose (`top_k` per layer) was not read back: count as [`Pass::ran_on_gpu`] would.
    #[cfg(feature = "ggml-gpu")]
    pub fn ran_all_refined(&mut self, top_k: usize, tokens: &[usize]) {
        if !self.decode {
            return;
        }
        for &t in tokens {
            let uses: Vec<ExpertUse> = (0..top_k).map(|rank| (t, 0.0, rank)).collect();
            for l in 0..self.tally.layer.len() {
                self.count(l, &uses, self.store.nb);
            }
        }
    }

    /// End the pass: fold it into the counters, the sessions' working sets and rate control, and
    /// queue the reads that the forecast and the leftover budget allow.
    pub fn finish(self, sessions: &mut [&mut Session]) {
        let (opts, store, stats) = (self.opts, self.store, self.stats);
        let tidal = opts.decode == Precision::Tidal;
        store.tick(self.sess.len());
        self.tally.add_to(stats);
        // fold this pass into each session's working set; after a prefill, forecast its decode
        let decay = |c: usize| (-(c as f32) * std::f32::consts::LN_2 / WS_HALF_LIFE).exp();
        for (s, sess) in sessions.iter_mut().enumerate() {
            let (cu, cr) = self.tally.sess[s];
            sess.cand_uses += cu;
            sess.cand_refined += cr;
            let count = self.sess.iter().filter(|&&x| x == s).count();
            if count == 0 {
                continue;
            }
            let f = decay(count);
            sess.mass.retain(|_, m| {
                *m *= f;
                *m > 1e-3
            });
            for (&k, &w) in &self.usage[s] {
                *sess.mass.entry(k).or_insert(0.0) += w;
            }
            if !self.decode && opts.forecast_slots > 0 && tidal {
                // technique 5: this prefill's heaviest experts are the forecast of the session's
                // next decode; keep their refinements resident and fetch the evicted ones now
                let mut v: Vec<(f32, u32)> = self.usage[s].iter().map(|(&k, &m)| (m, k)).collect();
                v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let keys: Vec<u32> = v
                    .into_iter()
                    .take(opts.forecast_slots)
                    .map(|(_, k)| k)
                    .collect();
                store.protect(&keys, opts.forecast_tokens as u64);
                for &k in &keys {
                    let (l, e) = (k as usize / store.experts, k as usize % store.experts);
                    if store.request(l, e) {
                        stats.issued.fetch_add(1, Relaxed);
                        stats.forecast_issued.fetch_add(1, Relaxed);
                    }
                }
            }
        }
        let mut left: usize = self.budget.iter().sum();
        if let Some(rate) = self.rate {
            let (sum, n) = self.values;
            rate.lock().update(
                opts.budget_bytes * self.sess.len(),
                self.granted,
                left,
                (n > 0).then(|| sum / n as f64),
                opts.rate_eta as f64,
                opts.rate_reservoir as f64,
            );
            // the leftover is carried in the reservoir, so it is not spent on hot experts too
            left = 0;
        }
        if tidal && opts.prefetch_hot {
            for (l, e) in store.hot_missing(left / store.low_rec.max(1)) {
                if store.request_if_heavier(l, e) {
                    stats.issued.fetch_add(1, Relaxed);
                    stats.hot_issued.fetch_add(1, Relaxed);
                }
            }
        }
    }
}

impl Tally {
    fn add_to(&self, s: &ModelStats) {
        for (to, n) in [
            (&s.all_uses, self.all),
            (&s.all_refined, self.all_refined),
            (&s.cand_uses, self.cand),
            (&s.cand_refined, self.cand_refined),
            (&s.cand_partial, self.cand_partial),
            (&s.cand_bundles, self.cand_bundles),
        ] {
            to.fetch_add(n, Relaxed);
        }
        if self.cand > 0 {
            let mut layers = s.layer_cand.lock();
            layers.resize(self.layer.len(), (0, 0));
            for (to, l) in layers.iter_mut().zip(&self.layer) {
                *to = (to.0 + l.0, to.1 + l.1);
            }
        }
    }
}

/// Rate control state, carried from one decode pass to the next (`RunOpts::rate_reservoir`).
///
/// Tidal's per-token budget used to be spent first-come in layer order, and bytes a token did
/// not spend were lost. Early layers took most of it: on OLMoE (top-2, 300 MB cache, 25 MB per
/// token) layer 5 ran 91% of its candidates refined and layer 15 only 47%. Video encoders solve
/// the same problem (a bit budget over frames of uneven difficulty) with a bit reservoir and a
/// Lagrangian price (lambda-domain rate control, Li et al., IEEE TIP 2014; JPEG2000's PCRD-opt,
/// Taubman 2000), and ad budget pacing with one dual price over many auctions (Balseiro, Lu and
/// Mirrokni, ICML 2020). Here: a pass may spend its own budget plus the reservoir; a read is
/// queued only if its value is at least `lambda`; afterwards `lambda` moves by a dual step
/// against the overspend and whatever was left (capped) becomes the next reservoir.
#[derive(Debug, Default, Clone, Copy)]
pub struct RateState {
    /// Price per read: the least value (gate^2 x error score) a read must have to be queued.
    pub lambda: f64,
    /// Unspent bytes carried into the next decode pass.
    pub reservoir: usize,
    /// Running mean of candidate values, the scale of `lambda`'s steps.
    pub vscale: f64,
}

impl RateState {
    /// Bytes a pass whose own budget is `base` may queue.
    pub fn allowance(&self, base: usize) -> usize {
        base + self.reservoir
    }

    /// Fold in a finished pass: it was allowed `allowed` bytes (from [`Self::allowance`]) and
    /// left `left` unspent; `mean_value` is the mean value of its refinement candidates.
    pub fn update(
        &mut self,
        base: usize,
        allowed: usize,
        left: usize,
        mean_value: Option<f64>,
        eta: f64,
        reservoir_tokens: f64,
    ) {
        if let Some(m) = mean_value {
            self.vscale = if self.vscale == 0.0 {
                m
            } else {
                0.95 * self.vscale + 0.05 * m
            };
        }
        let b = base.max(1) as f64;
        let over = (allowed.saturating_sub(left) as f64 - b) / b;
        self.lambda = (self.lambda + eta * self.vscale * over).max(0.0);
        self.reservoir = left.min((reservoir_tokens * b) as usize);
    }
}

/// Budget shares for agent priority: each active entry gets `w / sum(w)`, raised to at least
/// `floor` times an equal share (a starvation cap), with the rest of the budget split among the
/// others by weight. Inactive entries get 0. Shares of active entries sum to 1.
///
/// ```
/// use tidal_core::model::split_shares;
/// let s = split_shares(&[3.0, 1.0, 0.0], &[true, true, true], 0.5);
/// assert!((s[2] - 1.0 / 6.0).abs() < 1e-9); // half of an equal third
/// assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-9);
/// ```
pub fn split_shares(w: &[f64], active: &[bool], floor: f64) -> Vec<f64> {
    let n = active.iter().filter(|&&a| a).count();
    let mut out = vec![0.0; w.len()];
    if n == 0 {
        return out;
    }
    let min = floor.clamp(0.0, 1.0) / n as f64;
    // entries pinned at the floor; the rest share what is left by weight
    let mut pinned = vec![false; w.len()];
    loop {
        let free: f64 = 1.0 - min * pinned.iter().filter(|&&p| p).count() as f64;
        let sum: f64 = (0..w.len())
            .filter(|&i| active[i] && !pinned[i])
            .map(|i| w[i].max(0.0))
            .sum();
        let k = (0..w.len()).filter(|&i| active[i] && !pinned[i]).count() as f64;
        let mut changed = false;
        for i in 0..w.len() {
            if !active[i] {
                continue;
            }
            out[i] = if pinned[i] {
                min
            } else if sum > 0.0 {
                free * w[i].max(0.0) / sum
            } else {
                free / k.max(1.0)
            };
            if !pinned[i] && out[i] < min {
                pinned[i] = true;
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_state_tracks_the_budget() {
        let mut r = RateState::default();
        assert_eq!(r.allowance(100), 100);
        // a pass that left 40 of 100: price stays at 0, 40 carried
        r.update(100, 100, 40, Some(2.0), 0.5, 3.0);
        assert_eq!((r.lambda, r.reservoir, r.vscale), (0.0, 40, 2.0));
        assert_eq!(r.allowance(100), 140);
        // spending 140 of a 100 budget raises the price by eta * vscale * 0.4
        r.update(100, 140, 0, Some(2.0), 0.5, 3.0);
        assert!((r.lambda - 0.4).abs() < 1e-9, "{}", r.lambda);
        assert_eq!(r.reservoir, 0);
        // the reservoir is capped at reservoir_tokens budgets
        r.update(100, 100, 100, None, 0.5, 0.5);
        assert_eq!(r.reservoir, 50);
        // underspending lowers the price, never below 0
        for _ in 0..10 {
            r.update(100, 100, 100, None, 0.5, 0.5);
        }
        assert_eq!(r.lambda, 0.0);
    }
}
