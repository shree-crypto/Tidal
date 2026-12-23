#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Score run_bench.py outputs: accuracy with Wilson 95% intervals, paired differences, speed.

usage: score_bench.py TASKS_DIR RUNS_DIR [--ref NAME] [--json OUT.json]

  retrieval  the first number in the answer is the record's access code
  code       signature + docstring + completion passes every unit test (subprocess, 5 s limit)
  tool       valid: one JSON object with the tool's arguments of the right types;
             correct: every gold argument matches
Generated code runs in a subprocess with the isolated interpreter (-I) in a temporary folder."""
import json, math, os, random, re, subprocess, sys, tempfile

TYPES = {"book_table": {"party_size": int, "restaurant": str, "day": str, "time": str},
         "send_money": {"amount": (int, float), "to": str, "note": str},
         "set_reminder": {"minutes": int, "text": str},
         "convert": {"amount": (int, float), "from": str, "to": str}}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def parse_call(text):
    line = text.strip().split("\n")[0].strip()
    if "}" not in line:
        return None
    try:
        v = json.loads(line[: line.rfind("}") + 1])
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return None


def score_tool(task, text):
    c = parse_call(text)
    sch = TYPES.get(c.get("tool")) if c else None
    valid = bool(sch) and all(k in c and isinstance(c[k], t) and not isinstance(c[k], bool) for k, t in sch.items())
    ok = valid and all(k in c and (abs(c[k] - v) < 1e-6 if isinstance(v, (int, float)) and isinstance(c[k], (int, float)) else c[k] == v)
                       for k, v in task["gold"].items())
    return {"valid": valid, "correct": ok}


def score_retrieval(task, text):
    m = re.search(r"\d+", text)
    return {"correct": bool(m) and m.group(0) == task["answer"]}


def score_code(task, text):
    src = task["signature"] + '\n    """' + task["doc"] + '"""\n' + text + "\n\n"
    src += "\n".join(f"assert {t}" for t in task["tests"]) + "\nprint('ok')\n"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py")
        open(f, "w").write(src)
        try:
            r = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True, text=True, timeout=5)
            return {"correct": r.returncode == 0 and r.stdout.strip().endswith("ok")}
        except subprocess.TimeoutExpired:
            return {"correct": False}


SCORERS = {"tool": score_tool, "retrieval": score_retrieval, "code": score_code}


def paired(a, b, n=10000, seed=0):
    rng = random.Random(seed)
    d = [int(y) - int(x) for x, y in zip(a, b)]
    s = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), s[int(0.025 * n)], s[int(0.975 * n) - 1]


def main():
    tasks_dir, runs_dir = sys.argv[1], sys.argv[2]
    ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else None
    runs = sorted(d for d in os.listdir(runs_dir) if os.path.isfile(os.path.join(runs_dir, d, "manifest.json")))
    # families with a task file in tasks_dir (a retrieval-only set scores retrieval alone)
    fams = [f for f in SCORERS if os.path.isfile(os.path.join(tasks_dir, f"{f}.jsonl"))]
    res, per = {}, {}
    for run in runs:
        res[run], per[run] = {}, {}
        for fam in fams:
            scorer = SCORERS[fam]
            tasks = {t["id"]: t for t in map(json.loads, open(os.path.join(tasks_dir, f"{fam}.jsonl")))}
            outs = [json.loads(l) for l in open(os.path.join(runs_dir, run, f"{fam}.jsonl"))]
            sc = [(o["id"], scorer(tasks[o["id"]], o["text"])) for o in outs]
            per[run][fam] = {i: s["correct"] for i, s in sc}
            k, n = sum(s["correct"] for _, s in sc), len(sc)
            pre = sum(o["prompt_tokens"] - o["reused_tokens"] for o in outs)
            dec = sum(max((o["gen_tokens"] or 0) - 1, 0) for o in outs)
            r = {"n": n, "correct": k, "acc": k / n if n else 0, "ci95": wilson(k, n),
                 "prefill_tok_s": pre / max(sum(o["prefill_secs"] for o in outs), 1e-9),
                 "decode_tok_s": dec / max(sum(o["decode_secs"] for o in outs), 1e-9)}
            if fam == "tool":
                r["valid"] = sum(s["valid"] for _, s in sc)
            res[run][fam] = r
    for fam in fams:
        print(f"\n{fam}")
        for run in runs:
            r = res[run][fam]
            extra = f"  valid {r['valid']}/{r['n']}" if "valid" in r else ""
            print(f"  {run:<22} {r['correct']:3d}/{r['n']:<3d} {100 * r['acc']:5.1f}%  [{100 * r['ci95'][0]:4.1f}, {100 * r['ci95'][1]:4.1f}]"
                  f"{extra}  prefill {r['prefill_tok_s']:6.1f} tok/s  decode {r['decode_tok_s']:5.1f} tok/s")
        if ref and ref in per:
            for run in runs:
                if run == ref:
                    continue
                ids = sorted(per[ref][fam])
                d, lo, hi = paired([per[ref][fam][i] for i in ids], [per[run][fam].get(i, False) for i in ids])
                print(f"    {run} minus {ref}: {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    if "--json" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
