# SPDX-License-Identifier: AGPL-3.0-only
"""Reference logits for Tidal's Qwen3.5/3.6-MoE test, from Hugging Face transformers.

    python3 tools/qwen3_5_reference.py CHECKPOINT_DIR OUT.json

CHECKPOINT_DIR is what the test's `write_qwen3_5` writes (TIDAL_QWEN3_5_DUMP=DIR makes the test
write it there). The tokens are the test's: 0..TOKENS-1 times 37 mod 256, then a few repeats.
"""
import json
import sys

import torch
from safetensors.torch import load_file
from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

src, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(f"{src}/config.json"))["text_config"]
model = Qwen3_5MoeForCausalLM(Qwen3_5MoeTextConfig(**cfg)).float().eval()
sd = {}
for k, v in load_file(f"{src}/model.safetensors").items():
    sd[k.replace("model.language_model.", "model.")] = v.float()
missing, extra = model.load_state_dict(sd, strict=False)
assert not extra, extra
assert not [m for m in missing if "rotary" not in m], missing
toks = [i * 37 % 256 for i in range(12)] + [5, 99, 200, 7] * 4
with torch.no_grad():
    logits = model(torch.tensor([toks])).logits[0]
json.dump({"tokens": toks, "logits": [[round(x, 5) for x in row] for row in logits.tolist()]}, open(out, "w"))
print(f"{len(toks)} tokens, logits {tuple(logits.shape)}, top-1 {logits.argmax(-1).tolist()}")
