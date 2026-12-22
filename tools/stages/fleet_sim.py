#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""SIMULATED, not measured: peer-assisted deployment, remote expert execution and fleet
placement for Tidal pipeline stages (see docs/FLEET.md). Standard library only, fixed seeds.

    python3 tools/stages/fleet_sim.py [--json OUT.json]

Inputs are the OLMoE pack sizes and the loopback measurements in docs/STAGES.md; everything
else (link speeds, round trips, fault model) is an assumption stated next to the number.
"""
import argparse, json, random

# ---- measured inputs (OLMoE-1B-7B pack, docs/STAGES.md, December 22)
PACK = {"base": 2_013_265_920, "low": 1_610_612_736, "dense": 328_937_472}
LAYERS, EXPERTS, TOPK, HIDDEN = 16, 64, 8, 2048
LOW_REC = 1_572_864             # one expert's refinement planes on disk
GAP_MS_TIDAL = 93.0             # one-process decode gap, tidal mode, 4 vCPU VM
STAGE_RSS_GB = 1.46             # peak RSS of one of two stages
# ---- assumptions
GBE = 125e6                     # 1 Gb Ethernet, bytes/s, per direction
RTT_LAN_S = 0.25e-3             # wired LAN round trip
NVME_BPS = 2.0e9                # laptop NVMe random 1.5 MB reads


def deploy(hosts, stages, piece_mb=64, seeds=1, mode="peer"):
    """Ticks until every host holds the pack bytes its stage needs (shard-only), each tick one
    piece per host uplink and downlink at 1 GbE. Hosts are spread over stages round-robin.
    mode: 'seed' = only seeds upload; 'peer' = any host that holds a piece uploads it (rarest
    first). Returns seconds (pieces are hash-verified on arrival; activation is atomic, so a
    host serves only once its whole shard is in)."""
    total = sum(PACK.values())
    piece = piece_mb * 2**20
    npieces = -(-total // piece)
    per_stage = -(-npieces // stages)
    want = [set(range(s * per_stage, min(npieces, (s + 1) * per_stage))) for s in range(stages)]
    have = [set() for _ in range(hosts)]
    role = [h % stages for h in range(hosts)]
    seed_have = set(range(npieces))
    rng = random.Random(1)
    ticks = 0
    while any(not want[role[h]] <= have[h] for h in range(hosts)):
        ticks += 1
        count = {}
        for h in range(hosts):
            for p in have[h]:
                count[p] = count.get(p, 0) + 1
        busy_down = set()
        uploaders = [("seed", i) for i in range(seeds)]
        if mode == "peer":
            uploaders += [("host", h) for h in range(hosts) if have[h]]
        rng.shuffle(uploaders)
        for kind, u in uploaders:
            src = seed_have if kind == "seed" else have[u]
            best = None
            for h in range(hosts):
                if h in busy_down or (kind == "host" and h == u):
                    continue
                miss = (want[role[h]] - have[h]) & src
                if miss:
                    p = min(miss, key=lambda x: (count.get(x, 0), x))  # rarest first
                    if best is None or count.get(p, 0) < count.get(best[1], 0):
                        best = (h, p)
            if best:
                h, p = best
                have[h].add(p)
                busy_down.add(h)
                count[p] = count.get(p, 0) + 1
    return ticks * piece / GBE


def remote_experts():
    """Per decode token, what moving expert work over the LAN would cost vs local NVMe."""
    plane_local_ms = LOW_REC / NVME_BPS * 1e3
    plane_lan_ms = LOW_REC / GBE * 1e3
    act = HIDDEN * 2  # one f16 activation out, the gate-weighted sum of its experts back
    # one remote round trip per layer, on the critical path
    remote_exec_ms = LAYERS * (RTT_LAN_S + 2 * act / GBE) * 1e3
    return {
        "refinement read, local NVMe, ms per plane": round(plane_local_ms, 2),
        "refinement fetched over 1 GbE, ms per plane": round(plane_lan_ms, 2),
        "planes per token if every routed expert misses": LAYERS * TOPK,
        "all misses over 1 GbE, ms per token": round(LAYERS * TOPK * plane_lan_ms, 1),
        "remote execution, one batched round trip per layer, ms per token": round(remote_exec_ms, 2),
        "measured one-process decode gap, ms": GAP_MS_TIDAL,
    }


def placement(hosts=200, racks=10, ram_gb=(8, 16, 32), trials=2000, spare_frac=0.1):
    """Two-stage replicas on hosts of mixed RAM, 10% of stage slots kept as spares. One random
    rack fails (a shared power, switch or rollout fault); a broken replica is repaired if
    enough spare slots survive. Strategies:
    - 'replica spans two racks': each replica's stages in different racks, spares everywhere;
    - 'replica in one rack, spares in every rack': stages of a replica share a rack;
    - 'pooled': replicas packed rack by rack, all spares in one rack.
    Returns replicas before and after the fault, mean and worst over trials."""
    rng = random.Random(7)
    hs = [(h % racks, rng.choice(ram_gb)) for h in range(hosts)]
    slots = []  # (rack, host), one per stage that fits (2 GB left for the OS)
    for h, (r, ram) in enumerate(hs):
        slots += [(r, h)] * max(0, int((ram - 2) // STAGE_RSS_GB))
    slots.sort()
    by_rack = {}
    for sl in slots:
        by_rack.setdefault(sl[0], []).append(sl)

    def spares_everywhere():
        spare, used = [], {}
        for r, v in by_rack.items():
            k = int(len(v) * spare_frac)
            spare += v[:k]
            used[r] = v[k:]
        return spare, used

    def build(strategy):
        if strategy == "pooled":
            k = int(len(slots) * spare_frac)
            used = slots[:-k]
            return [(used[i], used[i + 1]) for i in range(0, len(used) - 1, 2)], slots[-k:]
        spare, used = spares_everywhere()
        reps = []
        if strategy == "local":
            for v in used.values():
                reps += [(v[i], v[i + 1]) for i in range(0, len(v) - 1, 2)]
        else:  # span: pair the two fullest racks each time
            while True:
                order = [r for r in sorted(used, key=lambda r: -len(used[r])) if used[r]]
                if len(order) < 2:
                    break
                reps.append((used[order[0]].pop(), used[order[1]].pop()))
        return reps, spare

    out = {}
    for name, strategy in [
        ("replica spans two racks", "span"),
        ("replica in one rack, spares in every rack", "local"),
        ("pooled, all spares in one rack", "pooled"),
    ]:
        reps, spare = build(strategy)
        after, broken = [], []
        for _ in range(trials):
            dead = rng.randrange(racks)
            pool = sum(1 for sl in spare if sl[0] != dead)
            n = hit = 0
            for a, b in reps:
                need = (a[0] == dead) + (b[0] == dead)
                hit += need > 0
                if need == 0:
                    n += 1
                elif pool >= need:
                    pool -= need
                    n += 1
            after.append(n)
            broken.append(hit)
        out[name] = {
            "replicas": len(reps),
            "spare stage slots": len(spare),
            "replicas broken by the fault, to replay (mean)": round(sum(broken) / trials, 1),
            "replicas after one rack fails (mean)": round(sum(after) / trials, 1),
            "worst case": min(after),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {"label": "SIMULATED (not measured); see docs/FLEET.md for assumptions"}
    dep = {}
    for n in [2, 4, 10, 25]:
        dep[n] = {
            "one seed, whole pack per host, s": round(deploy(n, 1, mode="seed"), 0),
            "one seed, shard only (2 stages), s": round(deploy(n, 2, mode="seed"), 0),
            "peer-assisted, shard only (2 stages), s": round(deploy(n, 2, mode="peer"), 0),
        }
    res["deployment of the 3.95 GB OLMoE pack at 1 GbE"] = dep
    res["remote expert work vs local NVMe"] = remote_experts()
    res["placement of 2-stage replicas, 200 hosts, 10 racks"] = placement()
    s = json.dumps(res, indent=2)
    print(s)
    if a.json:
        open(a.json, "w").write(s + "\n")


if __name__ == "__main__":
    main()
