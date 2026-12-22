# SPDX-License-Identifier: AGPL-3.0-only
"""Compare two logits files written by `tidal logits` / reference.py.
usage: python3 compare.py A.json B.json"""
import json, sys, math
a, b = (json.load(open(p)) for p in sys.argv[1:3])
assert a["ids"] == b["ids"], "different inputs"
n = len(a["ids"])
top1 = sum(a["positions"][i]["top"][0][0] == b["positions"][i]["top"][0][0] for i in range(n))
ov = sum(len({t[0] for t in a["positions"][i]["top"]} & {t[0] for t in b["positions"][i]["top"]}) for i in range(n)) / (10 * n)
la, lb = a["last_logits"], b["last_logits"]
mad = max(abs(x - y) for x, y in zip(la, lb))
def lsm(v):
    m = max(v); z = math.log(sum(math.exp(x - m) for x in v)); return [x - m - z for x in v]
pa, pb = lsm(la), lsm(lb)
kl = sum(math.exp(x) * (x - y) for x, y in zip(pa, pb))
print(json.dumps({"positions": n, "top1_agree": top1 / n, "top10_overlap": ov, "last_max_abs_logit_diff": mad, "last_kl": kl}))
