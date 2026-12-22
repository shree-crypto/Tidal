# SPDX-License-Identifier: AGPL-3.0-only
# Tidal reference logits for the tiny Qwen3-MoE checkpoint from qwen3_tiny_make.py, with the
# expert weights fake-quantised like the packer. usage (in ./qwen3-tiny): python3 qwen3_tiny_ref.py full|base
import torch, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import fake_quant
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from safetensors.torch import load_file
mode = sys.argv[1]
cfg = Qwen3MoeConfig(**{k:v for k,v in json.load(open('config.json')).items() if k!='model_type'})
cfg._attn_implementation = 'eager'
m = Qwen3MoeForCausalLM(cfg).to(torch.float32).eval()
w = {k: v.float() for k,v in load_file('model.safetensors').items()}
sd = m.state_dict()
I = cfg.moe_intermediate_size
with torch.no_grad():
    for n in sd:
        if 'experts.gate_up_proj' in n:
            pre = n.replace('gate_up_proj','')
            sd[n].copy_(torch.stack([torch.cat([fake_quant(w[f'{pre}{e}.gate_proj.weight'],mode), fake_quant(w[f'{pre}{e}.up_proj.weight'],mode)]) for e in range(cfg.num_experts)]))
        elif 'experts.down_proj' in n:
            pre = n.replace('down_proj','')
            sd[n].copy_(torch.stack([fake_quant(w[f'{pre}{e}.down_proj.weight'],mode) for e in range(cfg.num_experts)]))
        else:
            sd[n].copy_(w[n])
ids = [int(x) for x in open('ids.txt').read().split(',')]
with torch.no_grad():
    lg = m(torch.tensor([ids])).logits[0]
json.dump({"ids": ids, "positions": [{"top": [[int(j), float(lg[i,j])] for j in torch.topk(lg[i],10).indices]} for i in range(len(ids))], "last_logits": lg[-1].tolist()}, open(f'ref_{mode}.json','w'))
