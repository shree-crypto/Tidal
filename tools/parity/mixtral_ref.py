# SPDX-License-Identifier: AGPL-3.0-only
"""PyTorch reference for the Tidal engine on a Mixtral checkpoint small enough for RAM.

Loads transformers' own MixtralForCausalLM in f32 with the expert weights fake-quantised exactly
as the Rust packer does (see reference.py), and dense weights rounded to bf16 like a
`tidal pack --dense bf16` pack (norms and routers stay as in the checkpoint):
  --mode full   nested 4-bit, both planes      (tidal logits --mode full)
  --mode base   nested 4-bit, base plane only  (tidal logits --mode base --prefill base)
  --mode bf16   original expert weights

usage: python3 mixtral_ref.py MODEL_DIR --ids 1,2,3 | --text "..." --mode full --out ref.json
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import fake_quant
from transformers import AutoTokenizer, MixtralForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--ids")
ap.add_argument("--text")
ap.add_argument("--mode", default="full")
ap.add_argument("--out", required=True)
a = ap.parse_args()
m = MixtralForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "experts" in n:
            # [E, rows, cols]: quantised row by row in groups of 64 along cols, per expert
            p.copy_(torch.stack([fake_quant(p[e], a.mode) for e in range(p.shape[0])]))
        elif "norm" not in n and not n.endswith("mlp.gate.weight"):
            p.copy_(p.to(torch.bfloat16).float())
if a.ids:
    ids = [int(x) for x in a.ids.split(",")]
else:
    ids = AutoTokenizer.from_pretrained(a.model)(a.text, add_special_tokens=False)["input_ids"]
with torch.no_grad():
    lg = m(torch.tensor([ids])).logits[0]
json.dump({"ids": ids,
           "positions": [{"top": [[int(j), float(lg[i, j])] for j in torch.topk(lg[i], 10).indices]} for i in range(len(ids))],
           "last_logits": lg[-1].tolist()}, open(a.out, "w"))
print(f"{len(ids)} positions -> {a.out}")
