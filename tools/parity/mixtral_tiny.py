# SPDX-License-Identifier: AGPL-3.0-only
"""Tiny random Mixtral parity check.

  python3 mixtral_tiny.py make         writes ./mixtral-tiny: a random checkpoint in the Hugging
                                       Face hub layout (block_sparse_moe.experts.E.w1/w2/w3, bf16)
  python3 mixtral_tiny.py ref MODE     in ./mixtral-tiny: reference logits from transformers'
                                       MixtralForCausalLM, experts fake-quantised like the packer
                                       (MODE full = nested 4-bit, base = base plane only)

Then compare with `tidal logits` (crates/tidal-cli/tests/parity.rs does all of it).
"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import fake_quant
from transformers import MixtralConfig, MixtralForCausalLM
from safetensors.torch import load_file, save_file

DIR = './mixtral-tiny'
CFG = dict(vocab_size=512, hidden_size=256, intermediate_size=128, num_hidden_layers=2,
           num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_local_experts=8,
           num_experts_per_tok=2, rope_theta=1000000.0, rms_norm_eps=1e-5,
           max_position_embeddings=512, sliding_window=None, tie_word_embeddings=False)

def make():
    os.makedirs(DIR, exist_ok=True)
    torch.manual_seed(0)
    cfg = MixtralConfig(**CFG)
    m = MixtralForCausalLM(cfg).to(torch.float32)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'norm' in n: p.copy_(1 + 0.1 * torch.randn_like(p))
            else: p.copy_(0.05 * torch.randn_like(p))
    I, sd = cfg.intermediate_size, {}
    for n, p in m.state_dict().items():
        if 'experts.gate_up_proj' in n:
            pre = n.replace('mlp.experts.gate_up_proj', 'block_sparse_moe.experts.')
            for e in range(cfg.num_local_experts):
                sd[f'{pre}{e}.w1.weight'] = p[e, :I].contiguous().to(torch.bfloat16)
                sd[f'{pre}{e}.w3.weight'] = p[e, I:].contiguous().to(torch.bfloat16)
        elif 'experts.down_proj' in n:
            pre = n.replace('mlp.experts.down_proj', 'block_sparse_moe.experts.')
            for e in range(cfg.num_local_experts):
                sd[f'{pre}{e}.w2.weight'] = p[e].contiguous().to(torch.bfloat16)
        elif n.endswith('mlp.gate.weight'):
            sd[n.replace('mlp.gate', 'block_sparse_moe.gate')] = p.contiguous().to(torch.bfloat16)
        else:
            sd[n] = p.contiguous().to(torch.bfloat16)
    save_file(sd, f'{DIR}/model.safetensors')
    d = cfg.to_dict(); d['model_type'] = 'mixtral'
    json.dump(d, open(f'{DIR}/config.json', 'w'))

def ref(mode):
    cfg = MixtralConfig(**{k: v for k, v in json.load(open('config.json')).items() if k != 'model_type'})
    cfg._attn_implementation = 'eager'
    m = MixtralForCausalLM(cfg).to(torch.float32).eval()
    w = {k: v.float() for k, v in load_file('model.safetensors').items()}
    E = cfg.num_local_experts
    with torch.no_grad():
        for n, t in m.state_dict().items():
            ex = n.replace('mlp.experts.gate_up_proj', 'block_sparse_moe.experts.').replace('mlp.experts.down_proj', 'block_sparse_moe.experts.')
            if 'experts.gate_up_proj' in n:
                t.copy_(torch.stack([torch.cat([fake_quant(w[f'{ex}{e}.w1.weight'], mode),
                                                fake_quant(w[f'{ex}{e}.w3.weight'], mode)]) for e in range(E)]))
            elif 'experts.down_proj' in n:
                t.copy_(torch.stack([fake_quant(w[f'{ex}{e}.w2.weight'], mode) for e in range(E)]))
            elif n.endswith('mlp.gate.weight'):
                t.copy_(w[n.replace('mlp.gate', 'block_sparse_moe.gate')])
            else:
                t.copy_(w[n])
    ids = [int(x) for x in open('ids.txt').read().split(',')]
    with torch.no_grad():
        lg = m(torch.tensor([ids])).logits[0]
    json.dump({"ids": ids,
               "positions": [{"top": [[int(j), float(lg[i, j])] for j in torch.topk(lg[i], 10).indices]} for i in range(len(ids))],
               "last_logits": lg[-1].tolist()}, open(f'ref_{mode}.json', 'w'))

if __name__ == '__main__':
    make() if sys.argv[1] == 'make' else ref(sys.argv[2])
