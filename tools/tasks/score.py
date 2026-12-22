#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Score `tidal tasks` output under each escalation policy.

usage: score.py RAW.jsonl [--seeds 1000] [--json OUT.json] [--cost COST.json]

A policy answers each task with a call or abstains. Scored per policy:
  correct      answered, and every gold argument matches
  undetected   answered, and wrong (the costly case: a wrong tool call goes out)
  abstain      no call (the checks failed and escalation did not fix it)
  secs         generation wall time on the run's machine (4 threads), all phases; with --cost,
               modeled instead from token counts and per-token seconds measured in another
               setting (keys q2_prefill, q2_decode, q4_prefill, q4_decode), e.g. 4-bit planes
               read from the SSD
  q4_tokens    tokens run through the model with 4-bit experts

Policies:
  always-2bit, always-4bit        fixed precision, no checks
  2bit+checks                     2-bit, abstain when the checks fail
  rules                           2-bit; on a failed check regenerate at 4-bit; abstain if that fails
  selective                       2-bit; on a failed check re-score at 4-bit up to the failing field,
                                  abstain if 4-bit agrees, else resume at 4-bit from the disagreement
  random@selective                as rules, but tasks to regenerate at 4-bit are drawn at random
                                  until their 4-bit time equals selective's extra time (mean of seeds)
  pod:T, pod:T+checks             per-step escalation on low top-token probability (arXiv 2611.14418)
"""
import json, math, random, sys


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-6
    return a == b


def correct(call, gold):
    return isinstance(call, dict) and all(k in call and same(call[k], v) for k, v in gold.items())


def outcome(rec, gold, use_checks):
    """('correct'|'undetected'|'abstain') for a generation record."""
    if rec is None or rec.get("abstain") or (use_checks and not rec.get("check_ok")):
        return "abstain"
    return "correct" if correct(rec.get("call"), gold) else "undetected"


COST = None


def split(rec, r, kind):
    """(q2 prefill, q2 decode, q4 prefill, q4 decode) token counts of a record."""
    if "q4_prefill" in rec or "q2_prefill" in rec:
        p2, p4 = rec.get("q2_prefill", 0), rec.get("q4_prefill", 0)
    elif kind == "sel":
        # older runs: the decode part is what follows the first disagreement
        d = 0 if rec.get("abstain") else max(0, rec["tokens"] - (rec.get("diverged_at") or 0) - 1)
        p2, p4 = 0, rec["q4_tokens"] - d
    elif kind == "q4":
        p2, p4 = 0, r["request_tokens"]
    else:  # q2 and pod: the request is prefilled at 2-bit; pod's 4-bit steps are decode steps
        p2, p4 = r["request_tokens"], 0
    return p2, rec["q2_tokens"] - p2, p4, rec["q4_tokens"] - p4


def secs(rec, r, kind):
    if COST is None:
        return rec["secs"]
    c = split(rec, r, kind)
    return sum(n * COST[k] for n, k in zip(c, ("q2_prefill", "q2_decode", "q4_prefill", "q4_decode")))


def per_task(rows):
    """For each task and policy: (outcome, secs, q4_tokens)."""
    pol = {}
    for r in rows:
        g, q2, q4, sel = r["gold"], r["q2"], r["q4"], r.get("sel")
        s2, s4 = secs(q2, r, "q2"), secs(q4, r, "q4")
        ss = secs(sel, r, "sel") if sel else 0.0
        p = {}
        p["always-2bit"] = (outcome(q2, g, False), s2, 0)
        p["always-4bit"] = (outcome(q4, g, False), s4, q4["q4_tokens"])
        p["2bit+checks"] = (outcome(q2, g, True), s2, 0)
        if q2["check_ok"]:
            p["rules"] = p["selective"] = p["2bit+checks"]
        else:
            p["rules"] = (outcome(q4, g, True), s2 + s4, q4["q4_tokens"])
            p["selective"] = (outcome(sel, g, True), s2 + ss, sel["q4_tokens"])
        for k in r:
            if k.startswith("pod:"):
                v = r[k]
                sv = secs(v, r, "pod")
                p[k] = (outcome(v, g, False), sv, v["q4_tokens"])
                p[k + "+checks"] = (outcome(v, g, True), sv, v["q4_tokens"])
        pol[r["id"]] = p
    return pol


def totals(items):
    t = {"correct": 0, "undetected": 0, "abstain": 0, "secs": 0.0, "q4_tokens": 0}
    for o, s, q in items:
        t[o] += 1
        t["secs"] += s
        t["q4_tokens"] += q
    t["correct_per_min"] = 60 * t["correct"] / t["secs"] if t["secs"] else 0
    return t


def random_at_budget(rows, budget, seed):
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    up, spent = set(), 0.0
    for i in order:
        c = secs(rows[i]["q4"], rows[i], "q4")
        if spent + c > budget:
            continue
        up.add(i)
        spent += c
    items = []
    for i, r in enumerate(rows):
        g, q2, q4 = r["gold"], r["q2"], r["q4"]
        s2 = secs(q2, r, "q2")
        if i in up:
            items.append((outcome(q4, g, True), s2 + secs(q4, r, "q4"), q4["q4_tokens"]))
        else:
            items.append((outcome(q2, g, True), s2, 0))
    return totals(items)


def paired_ci(a, b, key, n=10000, seed=0):
    """95% bootstrap interval of sum(b) - sum(a) for an outcome, paired over tasks."""
    rng = random.Random(seed)
    d = [(1 if y == key else 0) - (1 if x == key else 0) for x, y in zip(a, b)]
    sums = sorted(sum(rng.choice(d) for _ in d) for _ in range(n))
    return sum(d), sums[int(0.025 * n)], sums[int(0.975 * n) - 1]


def main():
    args = sys.argv[1:]
    raw = args[0]
    seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 1000
    rows = [json.loads(l) for l in open(raw) if l.strip()]
    global COST
    if "--cost" in args:
        COST = json.load(open(args[args.index("--cost") + 1]))
        print("seconds modeled from", args[args.index("--cost") + 1], COST)
    pol = per_task(rows)
    names = list(next(iter(pol.values())).keys())
    res = {n: totals([pol[r["id"]][n] for r in rows]) for n in names}
    extra = res["selective"]["secs"] - res["always-2bit"]["secs"]
    rs = [random_at_budget(rows, extra, s) for s in range(seeds)]
    res["random@selective"] = {
        k: sum(x[k] for x in rs) / len(rs) for k in ("correct", "undetected", "abstain", "secs", "q4_tokens", "correct_per_min")
    }
    w = max(len(n) for n in res)
    print(f"{len(rows)} tasks")
    print(f"{'policy':<{w}}  correct  undetected  abstain  secs   4-bit tokens  correct/min")
    for n, t in res.items():
        print(f"{n:<{w}}  {t['correct']:7.1f}  {t['undetected']:10.1f}  {t['abstain']:7.1f}  {t['secs']:5.0f}  {t['q4_tokens']:12.0f}  {t['correct_per_min']:11.2f}")
    sel = [pol[r["id"]]["selective"][0] for r in rows]
    cis = {}
    for other in ("rules", "always-4bit", "2bit+checks", "always-2bit"):
        o = [pol[r["id"]][other][0] for r in rows]
        for key in ("correct", "undetected"):
            cis[f"selective-{other}:{key}"] = paired_ci(o, sel, key)
    print("\nselective minus other, paired bootstrap 95% interval (tasks):")
    for k, (d, lo, hi) in cis.items():
        print(f"  {k:<34} {d:+d}  [{lo:+d}, {hi:+d}]")
    esc = [r for r in rows if "sel" in r]
    gate_abstain = sum(1 for r in esc if r["sel"].get("abstain"))
    print(f"\n2-bit calls failing a check: {len(esc)}; selective abstained without regenerating on {gate_abstain}")
    if "--json" in args:
        json.dump({"tasks": len(rows), "policies": res, "ci": cis, "escalated": len(esc),
                   "gate_abstained": gate_abstain}, open(args[args.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
