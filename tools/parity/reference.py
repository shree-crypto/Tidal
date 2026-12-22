# SPDX-License-Identifier: AGPL-3.0-only
"""PyTorch reference for the Tidal engine (OLMoE).

Runs Hugging Face transformers' own OlmoeDecoderLayer, one layer at a time (the whole model in
f32 does not fit in RAM), with the expert weights fake-quantised exactly as the Rust packer does:
  --mode bf16   original weights (no quantisation)
  --mode full   nested 4-bit, both planes      (Rust --mode full)
  --mode base   nested 4-bit, base plane only  (Rust --mode base --prefill base)
Dense weights stay as in the checkpoint (bf16 -> f32), like the Rust bf16 pack.

usage: python3 reference.py MODEL_DIR --ids 1,2,3 --mode full --out ref.json
"""
import argparse, json, torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.olmoe import modeling_olmoe as M

G = 64

def fake_quant(w, mode):
    if mode == "bf16":
        return w
    rows, cols = w.shape
    g = w.reshape(rows, cols // G, G)
    mn = g.min(dim=-1, keepdim=True).values
    mx = g.max(dim=-1, keepdim=True).values
    s = ((mx - mn) / torch.tensor(15.0, dtype=torch.float32)).to(torch.float16).to(torch.float32)
    m = mn.to(torch.float16).to(torch.float32)
    safe = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.floor((g - m) / safe + 0.5).clamp(0, 15)
    q = torch.where(s > 0, q, torch.zeros_like(q))
    if mode == "full":
        out = m + q * s
    else:
        hi = torch.floor(q / 4)
        out = m + (4.0 * hi + 1.5) * s
    return out.reshape(rows, cols)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--mode", default="full", choices=["bf16", "full", "base"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = AutoConfig.from_pretrained(a.model)
    cfg._attn_implementation = "eager"
    idx = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
    handles = {}
    def T(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(f"{a.model}/{f}", "pt")
        return handles[f].get_tensor(name).to(torch.float32)

    ids = torch.tensor([[int(x) for x in a.ids.split(",")]])
    n = ids.shape[1]
    h = torch.nn.functional.embedding(ids, T("model.embed_tokens.weight"))
    rot = M.OlmoeRotaryEmbedding(cfg)
    pos = torch.arange(n)[None]
    pe = rot(h, pos)
    mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
    for l in range(cfg.num_hidden_layers):
        layer = M.OlmoeDecoderLayer(cfg, l).to(torch.float32)
        p = f"model.layers.{l}"
        sd = {}
        for k in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
            sd[f"self_attn.{k}.weight"] = T(f"{p}.self_attn.{k}.weight")
        sd["input_layernorm.weight"] = T(f"{p}.input_layernorm.weight")
        sd["post_attention_layernorm.weight"] = T(f"{p}.post_attention_layernorm.weight")
        sd["mlp.gate.weight"] = T(f"{p}.mlp.gate.weight")
        gu, dn = [], []
        for e in range(cfg.num_experts):
            q = f"{p}.mlp.experts.{e}"
            gu.append(torch.cat([fake_quant(T(f"{q}.gate_proj.weight"), a.mode), fake_quant(T(f"{q}.up_proj.weight"), a.mode)], 0))
            dn.append(fake_quant(T(f"{q}.down_proj.weight"), a.mode))
        sd["mlp.experts.gate_up_proj"] = torch.stack(gu)
        sd["mlp.experts.down_proj"] = torch.stack(dn)
        missing, unexpected = layer.load_state_dict(sd, strict=True), None
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=pe)
        h = out[0] if isinstance(out, tuple) else out
        del layer, sd, gu, dn
    norm = M.OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.copy_(T("model.norm.weight"))
    logits = norm(h)[0] @ T("lm_head.weight").T
    top = [{"top": [[int(j), float(logits[i, j])] for j in torch.topk(logits[i], 10).indices]} for i in range(n)]
    json.dump({"ids": ids[0].tolist(), "positions": top, "last_logits": logits[-1].tolist()}, open(a.out, "w"))

if __name__ == "__main__":
    main()
