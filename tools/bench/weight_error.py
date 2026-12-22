"""Relative squared error of llama.cpp Q4_K on sampled OLMoE expert matrices. Also writes their
f32 weights (w.f32, meta.txt) for `cargo run --release --example qerr -p tidal-core`, which gives
Tidal's 4-bit error on the same matrices.
usage: weight_error.py HF_DIR PURE_Q4_K.gguf LLAMA_CPP/gguf-py"""
import json, struct, sys, numpy as np
sys.path.insert(0, sys.argv[3])  # llama.cpp gguf-py
from gguf import GGUFReader
from gguf.quants import dequantize
M = sys.argv[1].rstrip("/") + "/"
idx = json.load(open(M + "model.safetensors.index.json"))["weight_map"]
def st(name):
    f = M + idx[name]
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n)); e = h[name]
        a, b = e["data_offsets"]; fh.seek(8 + n + a); raw = fh.read(b - a)
    u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(e["shape"])
r = GGUFReader(sys.argv[2])
gt = {t.name: t for t in r.tensors}
hf = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
out = open("w.f32", "wb"); meta = []; ref = []
for L in (0, 7, 15):
    for kind in ("gate", "up", "down"):
        t = gt[f"blk.{L}.ffn_{kind}_exps.weight"]
        for E in range(4):
            w = st(f"model.layers.{L}.mlp.experts.{E}.{hf[kind]}.weight")
            q = dequantize(np.asarray(t.data).reshape(64, -1)[E].reshape(w.shape[0], -1), t.tensor_type).reshape(w.shape)
            out.write(np.ascontiguousarray(w, np.float32).tobytes())
            meta.append((L, kind, E, w.shape[0], w.shape[1]))
            ref.append(float(((q - w) ** 2).mean() / (w ** 2).mean()))
json.dump({"meta": meta, "q4k_rel_mse": ref}, open("meta.json", "w"))
open("meta.txt", "w").write("\n".join(f"{m[3]} {m[4]}" for m in meta))
print("q4k mean rel mse", np.mean(ref))
