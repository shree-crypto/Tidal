// SPDX-License-Identifier: AGPL-3.0-only
//! Speculation without a second model: guess the next tokens by looking them up in the text so
//! far, run them all in one pass, and keep the ones the model would have written anyway.
//!
//! The guess is prompt lookup (Saxena 2023; llama.cpp's `lookup` and `ngram-*` drafts): what
//! followed the last place where the current last tokens appeared. How many tokens to guess
//! follows the rule of "Expert Bytes, Kernel Bandwidth and the Best Draft Length" (arXiv
//! 2610.34440): the k with the most expected tokens per second of pass time. Both sides of that
//! are measured while writing. Each pass size has its own measured time (a GPU's time need not
//! grow evenly with the tokens: on Vulkan 2 to 4 tokens cost more than 5); a size not measured
//! yet is taken as `one * (1 + MORE * (n - 1))`. Each length of match has its own hit rate, kept up to date on every token, guessed or not. So
//! guessing stops by itself when it does not pay, as a mixture often needs (Cascade, arXiv
//! 2506.20675: every guessed token brings its own experts), costs nothing while it is off, and
//! starts again when the text starts repeating.

use std::collections::{HashMap, VecDeque};

/// Lengths of the endings looked up, best first.
const GRAMS: [usize; 3] = [4, 2, 1];
/// Hit rates are kept for matches of 1, 2-3, 4-7, 8-15 and 16 or more tokens.
const CLASSES: usize = 5;
/// Cost of a further token in a pass, relative to a pass of one, before any is measured.
const MORE: f64 = 0.3;

/// Guesses for one session. [`crate::model::Model::next_logits`] drives it; a caller that batches
/// sessions uses [`Guesser::ready`], [`Guesser::plan`] and [`Guesser::ran`] itself.
pub struct Guesser {
    text: Vec<u32>,
    /// for each length in `GRAMS`: where the text continued after these tokens, last time
    last: [HashMap<u64, usize>; GRAMS.len()],
    /// (right, tried) by length of the match, decayed
    seen: [(f64, f64); CLASSES],
    /// most tokens guessed per pass; 0 turns guessing off
    max: usize,
    /// `[n]`: seconds of a pass over n tokens, as measured lately (0: not yet)
    secs: Vec<f64>,
    /// guessed tokens the last pass has run already, each with the logits after it
    ahead: VecDeque<(u32, Vec<f32>)>,
    /// passes run and tokens guessed in them, for reports
    pub passes: u64,
    pub guessed: u64,
}

/// FNV-1a of a few tokens. A collision only costs a wrong guess.
fn key(toks: &[u32]) -> u64 {
    toks.iter().fold(0xcbf2_9ce4_8422_2325, |h, &t| {
        (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl Guesser {
    /// Guesses for a session that has run `prompt`, at most `max` tokens per pass.
    pub fn new(max: usize, prompt: &[u32]) -> Self {
        let mut g = Self {
            text: Vec::new(),
            last: Default::default(),
            // before any evidence: longer matches are righter
            seen: [(0.8, 2.0), (1.0, 2.0), (1.4, 2.0), (1.7, 2.0), (1.9, 2.0)],
            max,
            secs: vec![0.0; max + 2],
            ahead: VecDeque::new(),
            passes: 0,
            guessed: 0,
        };
        if max > 0 {
            prompt.iter().for_each(|&t| g.push(t));
        }
        g
    }

    /// Where the text went on after the latest earlier place that ended like it does now, and the
    /// class of the match length.
    fn lookup(&self) -> Option<(usize, usize)> {
        let n = self.text.len();
        GRAMS.iter().zip(&self.last).find_map(|(&g, last)| {
            let at = *last.get(&key(&self.text[n.checked_sub(g)?..]))?;
            let same = (0..at.min(16))
                .take_while(|i| self.text[at - 1 - i] == self.text[n - 1 - i])
                .count();
            // 0: another ending with the same hash
            Some((at, same.checked_ilog2()? as usize))
        })
    }

    fn push(&mut self, t: u32) {
        if let Some((at, class)) = self.lookup() {
            let s = &mut self.seen[class];
            *s = (s.0 * 0.95 + f64::from(self.text[at] == t), s.1 * 0.95 + 1.0);
        }
        // indexed one token late, so the text's own end never matches itself
        let n = self.text.len();
        for (&g, last) in GRAMS.iter().zip(&mut self.last) {
            if n >= g {
                last.insert(key(&self.text[n - g..]), n);
            }
        }
        self.text.push(t);
    }

    fn guess(&self, most: usize) -> &[u32] {
        let Some((at, class)) = self.lookup() else {
            return &[];
        };
        let p = self.seen[class].0 / self.seen[class].1;
        let one = self.est(1);
        let (mut best, mut k_best) = (1.0, 0);
        let (mut tokens, mut pk) = (1.0, 1.0);
        for k in 1..=most.min(self.text.len() - at) {
            pk *= p;
            tokens += pk;
            let cost = if one > 0.0 {
                self.est(k + 1) / one
            } else {
                1.0 + MORE * k as f64
            };
            if tokens / cost > best {
                (best, k_best) = (tokens / cost, k);
            }
        }
        &self.text[at..at + k_best]
    }

    /// The model wrote `t`. If the last pass guessed it, returns the logits after it: no pass is
    /// needed. Otherwise the caller drops what the session holds beyond [`Guesser::held`] (see
    /// [`crate::model::Session::rollback`]) and runs [`Guesser::plan`].
    pub fn ready(&mut self, t: u32) -> Option<Vec<f32>> {
        if self.max > 0 {
            self.push(t);
        }
        match self.ahead.pop_front() {
            Some((g, logits)) if g == t => Some(logits),
            _ => {
                self.ahead.clear();
                None
            }
        }
    }

    /// Tokens in the session's KV cache that the model has not written (yet).
    pub fn held(&self) -> usize {
        self.ahead.len()
    }

    /// The tokens to run next: `t`, which [`Guesser::ready`] had no logits for, and at most
    /// `room` guesses.
    pub fn plan(&self, t: u32, room: usize) -> Vec<u32> {
        let mut v = vec![t];
        if self.max > 0 {
            v.extend_from_slice(self.guess(self.max.min(room)));
        }
        v
    }

    /// A pass ran `toks` (from [`Guesser::plan`]) in `secs` and gave `rows`, the logits after each
    /// token. Returns the first row. A pass shared with other sessions has no time of its own:
    /// `secs` is `None`.
    pub fn ran(&mut self, toks: &[u32], rows: Vec<f32>, secs: Option<f64>) -> Vec<f32> {
        if let Some(secs) = secs {
            self.timed(toks.len(), secs);
        }
        self.passes += 1;
        self.guessed += toks.len() as u64 - 1;
        let mut rows = rows.chunks(rows.len() / toks.len()).map(<[f32]>::to_vec);
        let first = rows.next().expect("a row per token");
        self.ahead = toks[1..].iter().copied().zip(rows).collect();
        first
    }

    /// Seconds of a pass over one token, and what a second token adds, as measured lately.
    pub fn cost(&self) -> (f64, f64) {
        let one = self.est(1);
        (one, (self.est(2) - one).max(0.0))
    }

    /// Seconds a pass over `n` tokens takes: as measured, else drawn between the nearest
    /// measured sizes, or on past the largest along the last two (0 with nothing measured).
    fn est(&self, n: usize) -> f64 {
        let m: Vec<(usize, f64)> = (1..self.secs.len())
            .filter(|&k| self.secs[k] > 0.0)
            .map(|k| (k, self.secs[k]))
            .collect();
        let line = |k: usize| 1.0 + MORE * (k - 1) as f64;
        let lo = m.iter().rev().find(|p| p.0 <= n);
        let hi = m.iter().find(|p| p.0 >= n);
        match (lo, hi) {
            (Some(&(a, sa)), Some(&(b, sb))) if a == b => sa.max(sb),
            (Some(&(a, sa)), Some(&(b, sb))) => sa + (sb - sa) * (n - a) as f64 / (b - a) as f64,
            (Some(&(a, sa)), None) => {
                let slope = match m.len() {
                    1 => sa / line(a) * MORE,
                    l => ((m[l - 1].1 - m[l - 2].1) / (m[l - 1].0 - m[l - 2].0) as f64).max(0.0),
                };
                sa + slope * (n - a) as f64
            }
            (None, Some(&(b, sb))) => sb * line(n) / line(b),
            (None, None) => 0.0,
        }
    }

    fn timed(&mut self, n: usize, secs: f64) {
        if n >= self.secs.len() {
            return;
        }
        let s = &mut self.secs[n];
        *s = if *s > 0.0 {
            *s + 0.2 * (secs - *s)
        } else {
            secs
        };
        if n == 1 {
            // forget slowly what longer passes cost, so a few slow ones cannot end guessing
            let line = |m: usize| secs * (1.0 + MORE * (m - 1) as f64);
            for m in 2..self.secs.len() {
                if self.secs[m] > 0.0 {
                    self.secs[m] += 0.01 * (line(m) - self.secs[m]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_what_followed_and_stops_when_it_does_not_pay() {
        let mut g = Guesser::new(8, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        g.timed(1, 1.0);
        for _ in 0..40 {
            g.timed(5, 1.4); // cheap checks: 0.1 of a pass per further token
        }
        assert_eq!(g.plan(9, 8), [9], "nothing repeats yet");
        for t in [1, 2, 3, 4, 5, 6] {
            assert!(g.ready(t).is_none());
        }
        assert_eq!(g.plan(6, 8)[..6], [6, 7, 8, 9, 1, 2]);
        assert_eq!(g.plan(6, 2), [6, 7, 8]);
        // the same ending, now followed by something else every time
        for t in 100..160 {
            [1, 2, t].map(|t| g.ready(t));
        }
        [1, 2].map(|t| g.ready(t));
        assert_eq!(g.plan(2, 8), [2], "guesses kept failing");
        // hit rates are kept while off, so it comes back
        for _ in 0..60 {
            [1, 2, 200].map(|t| g.ready(t));
        }
        [1, 2].map(|t| g.ready(t));
        assert_eq!(g.plan(2, 8)[..3], [2, 200, 1]);
        // checks that cost more than a pass each turn it off
        for _ in 0..40 {
            (2..=9).for_each(|n| g.timed(n, 4.0));
        }
        assert_eq!(g.plan(2, 8), [2]);
        assert_eq!(Guesser::new(0, &[1, 2, 3, 1, 2, 3]).plan(3, 8), [3]);
    }

    #[test]
    fn picks_the_pass_sizes_that_are_cheap_on_this_gpu() {
        // Vulkan on an L4 (OLMoE): passes of 2 to 4 tokens cost 3 to 6 passes of one, of 5 to
        // 8 tokens 2 to 2.5: guess 4 tokens or none, never 1 to 3
        let mut g = Guesser::new(7, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let sizes = [
            (1, 5.5),
            (2, 16.0),
            (3, 25.0),
            (4, 33.0),
            (5, 9.8),
            (6, 11.0),
            (7, 12.5),
            (8, 14.0),
        ];
        for _ in 0..40 {
            for (n, ms) in sizes {
                g.timed(n, ms);
            }
        }
        for t in [1, 2, 3, 4, 5, 6] {
            assert!(g.ready(t).is_none());
        }
        assert_eq!(g.plan(6, 7), [6, 7, 8, 9, 1], "4 guesses");
        assert_eq!(g.plan(6, 3), [6], "room for 3 at most: none pays");
    }

    #[test]
    fn hands_out_the_logits_of_right_guesses_once() {
        let mut g = Guesser::new(4, &[]);
        let first = g.ran(&[5, 6, 7], vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5], Some(1.0));
        assert_eq!((first, g.held()), (vec![0.0, 0.5], 2));
        assert_eq!(g.ready(6), Some(vec![1.0, 1.5]));
        assert_eq!(g.held(), 1);
        assert_eq!(g.ready(8), None, "7 was guessed");
        assert_eq!(g.held(), 0);
    }
}
