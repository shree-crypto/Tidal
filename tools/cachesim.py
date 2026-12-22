# SPDX-License-Identifier: AGPL-3.0-only
"""Replay real OLMoE routing traces through Tidal's refinement-cache rule.

Per token and layer the top `refine` experts by gate weight are refinement candidates (Tidal's
--refine-top). A candidate already cached is a hit (runs exact 4-bit); a miss is read (runs base
now, refined later) unless the policy refuses admission. Policies:
  lru     admit every miss, evict least recently used                      (Tidal default)
  mass    gate-weighted decayed mass, evict lowest, always admit          (Tidal --cache-policy mass)
  freq    TierKV adaptive: one vote per key per step, decayed, history kept after eviction,
          a miss is admitted only if it outscores the weakest resident    (from tierkv/moe.py)
  freqa   freq votes and eviction, but every miss is admitted (no bypass)
Batch b interleaves b workloads as b agents decoding in lockstep (one step = one token each).

usage: python3 cachesim.py TRACE_DIR [TOKENS] [POLICIES]
TRACE_DIR holds chat.npz, code.npz, prose.npz and tool.npz, each with `experts` (n, 16, 8) uint8
in gate order and `gates` (n, 16, 8) float16, recorded from OLMoE's routers (ids only, no text).
"""
import sys, json, math
import numpy as np

REC = 1.61e9 / 1024  # bytes of one OLMoE refinement record


def run(streams, policy, slots, refine=2, half_life=16.0):
    n = min(len(s[0]) for s in streams)
    L = streams[0][0].shape[1]
    lnd = -math.log(2) / half_life
    cache = {}            # key -> last-use step (lru) / True
    score = {}            # key -> (value, stamp)
    hits = cands = reads = 0
    def val(k, t):
        v, st = score.get(k, (0.0, t))
        return v * math.exp(lnd * (t - st))
    for t in range(n):
        for l in range(L):
            keys = {}
            for ex, gt in streams:
                for j in range(refine):
                    k = l * 64 + int(ex[t, l, j])
                    w = float(gt[t, l, j])
                    keys[k] = keys.get(k, 0.0) + w
            # votes first (the router has decided before the reads are queued)
            if policy in ("mass", "freq", "freqa"):
                for k, w in keys.items():
                    score[k] = (val(k, t) + (w if policy == "mass" else 1.0), t)
            if policy == "freq8":  # vote for every routed expert, as Tidal's observe() sees them
                seen = {l * 64 + int(ex[t, l, j]) for ex, _ in streams for j in range(ex.shape[2])}
                for k in seen:
                    score[k] = (val(k, t) + 1.0, t)
            for k in keys:
                cands += sum(1 for ex, _ in streams for j in range(refine) if l * 64 + int(ex[t, l, j]) == k)
                if k in cache:
                    hits += sum(1 for ex, _ in streams for j in range(refine) if l * 64 + int(ex[t, l, j]) == k)
                    cache[k] = t
                    continue
                if slots == 0:
                    continue
                if len(cache) >= slots:
                    if policy == "lru":
                        victim = min(cache, key=cache.get)
                    else:
                        victim = min(cache, key=lambda c: (val(c, t), cache[c]))
                        if policy in ("freq", "freq8") and val(victim, t) >= val(k, t):
                            continue  # admission refused: no read, runs base
                    del cache[victim]
                cache[k] = t
                reads += 1
    toks = n * len(streams)
    return {"policy": policy, "slots": slots, "batch": len(streams), "tokens": toks,
            "hit_rate": round(hits / cands, 4), "MB_read_per_token": round(reads * REC / toks / 1e6, 2)}


if __name__ == "__main__":
    names = ["chat", "code", "prose", "tool"]
    d = sys.argv[1]
    tr = {k: np.load(f"{d}/{k}.npz") for k in names}
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    data = {k: (v["experts"][:N], v["gates"][:N].astype(np.float32)) for k, v in tr.items()}
    rows = []
    POLS = sys.argv[3].split(",") if len(sys.argv) > 3 else ("lru", "mass", "freq", "freqa")
    for mb in (150, 300, 600):
        slots = int(mb * 1e6 // REC)
        for batch in (1, 4):
            sets = [[data[k]] for k in names] if batch == 1 else [[data[k] for k in names]]
            for pol in POLS:
                agg = [run(s, pol, slots) for s in sets]
                r = dict(agg[0]); r["cache_MB"] = mb
                r["hit_rate"] = round(sum(a["hit_rate"] for a in agg) / len(agg), 4)
                r["MB_read_per_token"] = round(sum(a["MB_read_per_token"] for a in agg) / len(agg), 2)
                rows.append(r); print(json.dumps(r), flush=True)
