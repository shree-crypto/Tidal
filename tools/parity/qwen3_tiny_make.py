# SPDX-License-Identifier: AGPL-3.0-only
# Writes a tiny random Qwen3-MoE checkpoint to ./qwen3-tiny (per-expert tensor names, bf16), then
# run qwen3_tiny_ref.py full|base in that folder and compare with `tidal logits`.
import torch, json, inspect, os
os.makedirs('./qwen3-tiny', exist_ok=True)
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen3_moe import modeling_qwen3_moe as M
from safetensors.torch import save_file
src = inspect.getsource(M.Qwen3MoeExperts.forward) if hasattr(M,'Qwen3MoeExperts') else ''
print('chunk' in src, 'gate_up_proj' in src)
torch.manual_seed(0)
cfg = Qwen3MoeConfig(vocab_size=512, hidden_size=256, intermediate_size=512, moe_intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_experts=8, num_experts_per_tok=2, norm_topk_prob=True,
    rope_theta=1000000.0, rms_norm_eps=1e-6, max_position_embeddings=512, tie_word_embeddings=False, decoder_sparse_step=1, mlp_only_layers=[])
m = Qwen3MoeForCausalLM(cfg).to(torch.float32)
with torch.no_grad():
    for n,p in m.named_parameters():
        if 'norm' in n: p.copy_(1 + 0.1*torch.randn_like(p))
        else: p.copy_(0.05*torch.randn_like(p))
sd = {}
for n,p in m.state_dict().items():
    if 'experts.gate_up_proj' in n:
        pre = n.replace('gate_up_proj','')
        I = cfg.moe_intermediate_size
        for e in range(cfg.num_experts):
            sd[f'{pre}{e}.gate_proj.weight'] = p[e,:I].contiguous().to(torch.bfloat16)
            sd[f'{pre}{e}.up_proj.weight'] = p[e,I:].contiguous().to(torch.bfloat16)
    elif 'experts.down_proj' in n:
        pre = n.replace('down_proj','')
        for e in range(cfg.num_experts):
            sd[f'{pre}{e}.down_proj.weight'] = p[e].contiguous().to(torch.bfloat16)
    else:
        sd[n] = p.contiguous().to(torch.bfloat16)
print([k for k in sd if 'layers.0' in k][:12])
save_file(sd, './qwen3-tiny/model.safetensors')
d = cfg.to_dict(); d['model_type']='qwen3_moe'; json.dump(d, open('./qwen3-tiny/config.json','w'))
torch.save(m.state_dict(), './qwen3-tiny/full.pt')
