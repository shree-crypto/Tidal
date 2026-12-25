#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""The first LAYERS layers of a Hugging Face safetensors checkpoint, fetched tensor by tensor with
HTTP range requests, as one small checkpoint Tidal can pack: a smoke test of a big model on a
rented machine before its whole download is spent.

    python3 tools/fetch_layers.py Qwen/Qwen3.5-122B-A10B-FP8 OUT_DIR LAYERS

Keeps the embedding, the output head, the final norm and every tensor of layers 0..LAYERS-1 (the
vision tower and the multi-token-prediction head are left out), and writes config.json with
LAYERS layers, plus the tokenizer files. Standard library only; uses curl."""
import json, os, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

repo, out, layers = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
url = lambda f: f"https://huggingface.co/{repo}/resolve/main/{f}"


def get(f, a=None, b=None):
    cmd = ["curl", "-sfL", "--retry", "5", url(f)] + ([] if a is None else ["-r", f"{a}-{b - 1}"])
    return subprocess.run(cmd, check=True, capture_output=True).stdout


wmap = json.loads(get("model.safetensors.index.json"))["weight_map"]
cfg = json.loads(get("config.json"))
t = cfg.get("text_config", cfg)
pre = "model.language_model." if "text_config" in cfg else "model."


def wanted(n):
    if n.startswith(("model.visual", "mtp.")):
        return False
    if n.startswith(pre + "layers."):
        return int(n[len(pre) + 7:].split(".")[0]) < layers
    return True


names = sorted(n for n in wmap if wanted(n))
heads = {}
for f in sorted({wmap[n] for n in names}):
    k = struct.unpack("<Q", get(f, 0, 8))[0]
    heads[f] = (8 + k, json.loads(get(f, 8, 8 + k)))
meta, pos = {}, 0
for n in names:
    h = heads[wmap[n]][1][n]
    a, b = h["data_offsets"]
    meta[n] = {"dtype": h["dtype"], "shape": h["shape"], "data_offsets": [pos, pos + b - a]}
    pos += b - a
hdr = json.dumps(meta).encode()
hdr += b" " * (-len(hdr) % 8)
path, start = f"{out}/model.safetensors", 8 + len(hdr)
# Resume a cut-off run: tensors are written in order, so every one that ends before the file's
# end is whole. Only when the header is the same one.
done = 0
if os.path.exists(path):
    with open(path, "rb") as o:
        if o.read(8 + len(hdr)) == struct.pack("<Q", len(hdr)) + hdr:
            done = os.path.getsize(path) - start
todo = [n for n in names if meta[n]["data_offsets"][1] > done]
with open(path, "r+b" if done else "wb") as o:
    o.write(struct.pack("<Q", len(hdr)) + hdr)
    o.truncate(start + (meta[todo[0]]["data_offsets"][0] if todo else pos))

    def fetch(n):
        base, h = heads[wmap[n]]
        a, b = h[n]["data_offsets"]
        return n, get(wmap[n], base + a, base + b)

    # Thousands of small tensors: fetch 16 at a time, write in order.
    with ThreadPoolExecutor(16) as ex:
        for i, (n, data) in enumerate(ex.map(fetch, todo)):
            o.seek(start + meta[n]["data_offsets"][0])
            o.write(data)
            print(f"\r{i + 1}/{len(todo)} tensors fetched", end="", flush=True)
print()
t["num_hidden_layers"] = layers
if "layer_types" in t:
    t["layer_types"] = t["layer_types"][:layers]
json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
for f in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
    try:
        open(f"{out}/{f}", "wb").write(get(f))
    except subprocess.CalledProcessError:
        pass
print(f"{len(names)} tensors of {layers} layers in {out}")
