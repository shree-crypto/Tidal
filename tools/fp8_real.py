# Fetches a few real tensors of Qwen3.5-122B-A10B from both Qwen repos by HTTP range, and writes
# fp8/model.safetensors (FP8 bytes + scales, as published), ref.safetensors (torch's dequant, f32)
# and reports FP8-vs-BF16 relative error.
import json, struct, subprocess, sys, os, torch
from safetensors.torch import save_file
out = sys.argv[1]; os.makedirs(f"{out}/fp8", exist_ok=True)
R = {"bf16": "Qwen/Qwen3.5-122B-A10B", "fp8": "Qwen/Qwen3.5-122B-A10B-FP8"}
def url(repo, f): return f"https://huggingface.co/{R[repo]}/resolve/main/{f}"
def get(u, a, b):
    return subprocess.run(["curl", "-sfL", "-r", f"{a}-{b - 1}", u], check=True, capture_output=True).stdout
hdr = {}
def header(repo, f):
    if (repo, f) not in hdr:
        n = struct.unpack("<Q", get(url(repo, f), 0, 8))[0]
        hdr[(repo, f)] = (8 + n, json.loads(get(url(repo, f), 8, 8 + n)))
    return hdr[(repo, f)]
def tensor(repo, f, name, first=None):
    base, h = header(repo, f); t = h[name]; a, b = t["data_offsets"]
    if first is not None: b = a + first
    return t, get(url(repo, f), base + a, base + b)
idx = {k: json.load(open(f"/home/user/fp8real/{k}-index.json"))["weight_map"] for k in R}
P = "model.language_model.layers.0."
fp8_t, ref_t, rep = {}, {}, []
E = 2
gu = P + "mlp.experts.gate_up_proj"; dn = P + "mlp.experts.down_proj"
tg, bg = tensor("bf16", idx["bf16"][gu], gu, first=E * 2048 * 3072 * 2)
td, bd = tensor("bf16", idx["bf16"][dn], dn, first=E * 3072 * 1024 * 2)
print("bf16 shapes", tg["shape"], tg["dtype"], td["shape"])
bfg = torch.frombuffer(bytearray(bg), dtype=torch.bfloat16).float().reshape(E, 2048, 3072)
bfd = torch.frombuffer(bytearray(bd), dtype=torch.bfloat16).float().reshape(E, 3072, 1024)
for e in range(E):
    for part, ref in [("gate_proj", bfg[e, :1024]), ("up_proj", bfg[e, 1024:]), ("down_proj", bfd[e])]:
        n = f"{P}mlp.experts.{e}.{part}.weight"
        tw, w = tensor("fp8", idx["fp8"][n], n); ts, s = tensor("fp8", idx["fp8"][n + "_scale_inv"], n + "_scale_inv")
        assert tw["dtype"] == "F8_E4M3", tw["dtype"]
        q = torch.frombuffer(bytearray(w), dtype=torch.float8_e4m3fn).reshape(tw["shape"])
        sdt = {"F32": torch.float32, "BF16": torch.bfloat16}[ts["dtype"]]
        sc = torch.frombuffer(bytearray(s), dtype=sdt).float().reshape(ts["shape"])
        deq = q.float() * sc.repeat_interleave(128, 0)[: q.shape[0]].repeat_interleave(128, 1)[:, : q.shape[1]]
        err = ((deq - ref).norm() / ref.norm()).item()
        rep.append(f"{n.split('layers.0.')[1]}: {tw['shape']}, scales {ts['shape']} {ts['dtype']}, FP8 vs BF16 relative error {err:.4f}")
        fp8_t[n] = q; fp8_t[n + "_scale_inv"] = sc.to(sdt); ref_t[n] = deq
save_file(fp8_t, f"{out}/fp8/model.safetensors"); save_file(ref_t, f"{out}/ref.safetensors")
print("\n".join(rep))
