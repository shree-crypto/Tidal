// SPDX-License-Identifier: AGPL-3.0-only
//! Shared test helpers: tiny random MoE checkpoints written on the fly, so the tests need no
//! downloads. Also used by the tidal-cli tests (included with `#[path]`).
#![allow(dead_code)]

use safetensors::tensor::{Dtype, TensorView};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tidal_core::model::{Model, RunOpts, Session};
use tidal_core::spec::Guesser;

/// Supported model families, as written in `config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Qwen3Moe,
    Olmoe,
    Mixtral,
}

/// Shape of the tiny checkpoint. hidden and inter must be multiples of 64 (the packer's group).
#[derive(Clone, Copy, Debug)]
pub struct Tiny {
    pub family: Family,
    pub vocab: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub experts: usize,
    pub top_k: usize,
    pub layers: usize,
    /// tie lm_head to the embeddings (no lm_head tensor is written)
    pub tie: bool,
}

impl Tiny {
    pub fn new(family: Family) -> Self {
        Self {
            family,
            vocab: 256,
            hidden: 128,
            heads: 2,
            kv_heads: 1,
            head_dim: 64,
            inter: 64,
            experts: 4,
            top_k: 2,
            layers: 2,
            tie: false,
        }
    }
}

/// Deterministic xorshift in [-1, 1).
pub fn rng(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    ((*s >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
}

/// A fresh, empty directory under the system temp dir, unique per process and `name`.
pub fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tidal-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Write `model.safetensors` and `config.json` for a tiny random checkpoint into `dir`.
pub fn write_checkpoint(dir: &Path, t: &Tiny, seed: u64) {
    let (v, h, hd) = (t.vocab, t.hidden, t.head_dim);
    let mut seed = seed;
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, norm: bool| {
        let n: usize = shape.iter().product();
        let data: Vec<u8> = (0..n)
            .flat_map(|_| {
                let x = if norm {
                    1.0 + 0.1 * rng(&mut seed)
                } else {
                    scale * rng(&mut seed)
                };
                half::bf16::from_f32(x).to_le_bytes()
            })
            .collect();
        tensors.push((name, shape, data));
    };
    add("model.embed_tokens.weight".into(), vec![v, h], 0.5, false);
    if !t.tie {
        add("lm_head.weight".into(), vec![v, h], 0.2, false);
    }
    add("model.norm.weight".into(), vec![h], 0.0, true);
    for l in 0..t.layers {
        let p = format!("model.layers.{l}");
        let (qd, kd) = (t.heads * hd, t.kv_heads * hd);
        add(
            format!("{p}.self_attn.q_proj.weight"),
            vec![qd, h],
            0.1,
            false,
        );
        add(
            format!("{p}.self_attn.k_proj.weight"),
            vec![kd, h],
            0.1,
            false,
        );
        add(
            format!("{p}.self_attn.v_proj.weight"),
            vec![kd, h],
            0.1,
            false,
        );
        add(
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, qd],
            0.1,
            false,
        );
        match t.family {
            // RMSNorm over each head
            Family::Qwen3Moe => {
                add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.0, true);
                add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.0, true);
            }
            // RMSNorm over the whole projection
            Family::Olmoe => {
                add(format!("{p}.self_attn.q_norm.weight"), vec![qd], 0.0, true);
                add(format!("{p}.self_attn.k_norm.weight"), vec![kd], 0.0, true);
            }
            Family::Mixtral => {}
        }
        add(format!("{p}.input_layernorm.weight"), vec![h], 0.0, true);
        add(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            0.0,
            true,
        );
        let (moe, names) = match t.family {
            Family::Mixtral => ("block_sparse_moe", ["w1", "w3", "w2"]),
            _ => ("mlp", ["gate_proj", "up_proj", "down_proj"]),
        };
        add(
            format!("{p}.{moe}.gate.weight"),
            vec![t.experts, h],
            0.3,
            false,
        );
        for x in 0..t.experts {
            let e = format!("{p}.{moe}.experts.{x}");
            add(
                format!("{e}.{}.weight", names[0]),
                vec![t.inter, h],
                0.1,
                false,
            );
            add(
                format!("{e}.{}.weight", names[1]),
                vec![t.inter, h],
                0.1,
                false,
            );
            add(
                format!("{e}.{}.weight", names[2]),
                vec![h, t.inter],
                0.1,
                false,
            );
        }
    }
    let views: HashMap<String, TensorView> = tensors
        .iter()
        .map(|(n, s, d)| {
            (
                n.clone(),
                TensorView::new(Dtype::BF16, s.clone(), d).unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(&views, &None, &dir.join("model.safetensors")).unwrap();
    std::fs::write(dir.join("config.json"), config_json(t).to_string()).unwrap();
}

/// The Hugging Face `config.json` for `t`.
pub fn config_json(t: &Tiny) -> serde_json::Value {
    let mut c = serde_json::json!({
        "vocab_size": t.vocab, "hidden_size": t.hidden, "num_hidden_layers": t.layers,
        "num_attention_heads": t.heads, "num_key_value_heads": t.kv_heads, "head_dim": t.head_dim,
        "num_experts_per_tok": t.top_k, "rope_theta": 1000000.0, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": t.tie, "max_position_embeddings": 512, "eos_token_id": 255
    });
    let o = c.as_object_mut().unwrap();
    match t.family {
        Family::Qwen3Moe => {
            o.insert("model_type".into(), "qwen3_moe".into());
            o.insert("num_experts".into(), t.experts.into());
            o.insert("moe_intermediate_size".into(), t.inter.into());
            o.insert("norm_topk_prob".into(), true.into());
        }
        Family::Olmoe => {
            o.insert("model_type".into(), "olmoe".into());
            o.insert("num_experts".into(), t.experts.into());
            o.insert("intermediate_size".into(), t.inter.into());
        }
        Family::Mixtral => {
            o.insert("model_type".into(), "mixtral".into());
            o.insert("num_local_experts".into(), t.experts.into());
            o.insert("intermediate_size".into(), t.inter.into());
        }
    }
    c
}

/// The tiny Qwen3.5/3.6-MoE checkpoint [`write_qwen3_5`] writes: 4 layers (3 with linear
/// attention, the 4th with gated attention), a shared expert, 4 routed experts of which 2 run.
pub const QWEN3_5_TINY: Tiny = Tiny {
    family: Family::Qwen3Moe,
    vocab: 256,
    hidden: 128,
    heads: 2,
    kv_heads: 1,
    head_dim: 64,
    inter: 64,
    experts: 4,
    top_k: 2,
    layers: 4,
    tie: false,
};

/// Write a tiny random Qwen3.5/3.6-MoE checkpoint the way the real ones are stored: under
/// `model.language_model.`, all experts of a layer in two tensors, the zero-centred norms near
/// 0. `tools/qwen3_5_reference.py` runs it through Hugging Face transformers.
pub fn write_qwen3_5(dir: &Path, seed: u64) {
    write_qwen3_5_layers(dir, seed, QWEN3_5_TINY.layers)
}

/// [`write_qwen3_5`] with `layers` layers (every 4th with attention).
pub fn write_qwen3_5_layers(dir: &Path, seed: u64, layers: usize) {
    write_qwen3_5_heads(dir, seed, layers, 4)
}

/// [`write_qwen3_5_layers`] with `vh` linear-attention value heads for its 2 key heads
/// (Qwen3.6-35B has 2 value heads a key head, Qwen3.5-122B 4).
pub fn write_qwen3_5_heads(dir: &Path, seed: u64, layers: usize, vh: usize) {
    let t = Tiny {
        layers,
        ..QWEN3_5_TINY
    };
    let (v, h, hd, i) = (t.vocab, t.hidden, t.head_dim, t.inter);
    let (kh, sd, conv) = (2usize, 32usize, 4usize);
    let mut seed = seed;
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    // values c + scale * uniform(-1, 1)
    let mut add = |name: String, shape: Vec<usize>, c: f32, scale: f32| {
        let n: usize = shape.iter().product();
        let data: Vec<u8> = (0..n)
            .flat_map(|_| half::bf16::from_f32(c + scale * rng(&mut seed)).to_le_bytes())
            .collect();
        tensors.push((name, shape, data));
    };
    let pf = "model.language_model";
    add(format!("{pf}.embed_tokens.weight"), vec![v, h], 0.0, 0.5);
    add("lm_head.weight".into(), vec![v, h], 0.0, 0.2);
    add(format!("{pf}.norm.weight"), vec![h], 0.0, 0.1);
    for l in 0..t.layers {
        let p = format!("{pf}.layers.{l}");
        add(format!("{p}.input_layernorm.weight"), vec![h], 0.0, 0.1);
        add(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            0.0,
            0.1,
        );
        if (l + 1) % 4 != 0 {
            let a = format!("{p}.linear_attn");
            let cd = (2 * kh + vh) * sd;
            add(format!("{a}.in_proj_qkv.weight"), vec![cd, h], 0.0, 0.1);
            add(format!("{a}.in_proj_z.weight"), vec![vh * sd, h], 0.0, 0.1);
            add(format!("{a}.in_proj_b.weight"), vec![vh, h], 0.0, 0.1);
            add(format!("{a}.in_proj_a.weight"), vec![vh, h], 0.0, 0.1);
            add(format!("{a}.conv1d.weight"), vec![cd, 1, conv], 0.0, 0.3);
            add(format!("{a}.dt_bias"), vec![vh], 0.0, 1.0);
            add(format!("{a}.A_log"), vec![vh], 1.0, 1.0);
            add(format!("{a}.norm.weight"), vec![sd], 1.0, 0.1);
            add(format!("{a}.out_proj.weight"), vec![h, vh * sd], 0.0, 0.1);
        } else {
            let a = format!("{p}.self_attn");
            let (qd, kd) = (t.heads * hd, t.kv_heads * hd);
            add(format!("{a}.q_proj.weight"), vec![2 * qd, h], 0.0, 0.1);
            add(format!("{a}.k_proj.weight"), vec![kd, h], 0.0, 0.1);
            add(format!("{a}.v_proj.weight"), vec![kd, h], 0.0, 0.1);
            add(format!("{a}.o_proj.weight"), vec![h, qd], 0.0, 0.1);
            add(format!("{a}.q_norm.weight"), vec![hd], 0.0, 0.1);
            add(format!("{a}.k_norm.weight"), vec![hd], 0.0, 0.1);
        }
        let m = format!("{p}.mlp");
        add(format!("{m}.gate.weight"), vec![t.experts, h], 0.0, 0.3);
        add(
            format!("{m}.experts.gate_up_proj"),
            vec![t.experts, 2 * i, h],
            0.0,
            0.1,
        );
        add(
            format!("{m}.experts.down_proj"),
            vec![t.experts, h, i],
            0.0,
            0.1,
        );
        add(
            format!("{m}.shared_expert.gate_proj.weight"),
            vec![i, h],
            0.0,
            0.1,
        );
        add(
            format!("{m}.shared_expert.up_proj.weight"),
            vec![i, h],
            0.0,
            0.1,
        );
        add(
            format!("{m}.shared_expert.down_proj.weight"),
            vec![h, i],
            0.0,
            0.1,
        );
        add(
            format!("{m}.shared_expert_gate.weight"),
            vec![1, h],
            0.0,
            0.3,
        );
    }
    let views: HashMap<String, TensorView> = tensors
        .iter()
        .map(|(n, s, d)| {
            (
                n.clone(),
                TensorView::new(Dtype::BF16, s.clone(), d).unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(&views, &None, &dir.join("model.safetensors")).unwrap();
    let c = serde_json::json!({
        "model_type": "qwen3_5_moe", "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_moe_text", "vocab_size": v, "hidden_size": h,
            "num_hidden_layers": t.layers, "num_attention_heads": t.heads,
            "num_key_value_heads": t.kv_heads, "head_dim": hd, "attn_output_gate": true,
            "full_attention_interval": 4, "linear_conv_kernel_dim": conv,
            "linear_key_head_dim": sd, "linear_value_head_dim": sd,
            "linear_num_key_heads": kh, "linear_num_value_heads": vh,
            "moe_intermediate_size": i, "shared_expert_intermediate_size": i,
            "num_experts": t.experts, "num_experts_per_tok": t.top_k, "rms_norm_eps": 1e-6,
            "eos_token_id": 255, "max_position_embeddings": 512, "tie_word_embeddings": false,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10],
                "mrope_interleaved": true}
        }
    });
    std::fs::write(dir.join("config.json"), c.to_string()).unwrap();
}

/// A word-level `tokenizer.json` over the words `w0 .. w{vocab-2}` plus `[UNK]`, enough for the
/// CLI commands that tokenize text.
pub fn write_tokenizer(dir: &Path, vocab: usize) {
    let mut words = serde_json::Map::new();
    for i in 0..vocab - 1 {
        words.insert(format!("w{i}"), i.into());
    }
    words.insert("[UNK]".into(), (vocab - 1).into());
    let tk = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": words, "unk_token": "[UNK]"}
    });
    std::fs::write(dir.join("tokenizer.json"), tk.to_string()).unwrap();
}

/// Max of |a - b| / (1 + |a|) over two logit vectors.
pub fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / (1.0 + x.abs()))
        .fold(0.0, f32::max)
}

/// [`Model::next_logits`] without a clock: a pass over a tiny model takes microseconds, so what
/// a guess is measured to cost, and with it the number of passes, would vary from run to run.
pub fn next_logits_untimed(
    m: &Model,
    s: &mut Session,
    t: u32,
    opts: &RunOpts,
    g: &mut Guesser,
) -> Vec<f32> {
    let len = s.kv.len - g.held();
    if let Some(logits) = g.ready(t) {
        return logits;
    }
    s.rollback(len);
    let toks = g.plan(t, 64);
    let batch: Vec<(usize, u32)> = toks.iter().map(|&t| (0, t)).collect();
    let rows = m.decode_batch(&mut [s], &batch, opts).pop().unwrap();
    g.ran(&toks, rows, None)
}

/// FP8 E4M3 code to f32 (the test's own copy of the format's rule).
fn e4m3(b: u8) -> f32 {
    let (e, m) = (((b >> 3) & 0xf) as i32, (b & 7) as f32);
    let v = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// From the BF16 Qwen3.5 checkpoint in `src`, two twins: `fp8` laid out as Qwen's -FP8 releases
/// are (each expert's matrices apart, matrices in FP8 E4M3 with a scale per 128 x 128 block
/// beside them as `NAME_scale_inv`, the small and sensitive tensors left as they are), and `f32`
/// with the same values the FP8 codes stand for, in f32. Both pack to the same model.
pub fn write_qwen3_5_fp8_twins(src: &Path, fp8: &Path, f32_dir: &Path) {
    use safetensors::SafeTensors;
    let bytes = std::fs::read(src.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let widen = |d: &[u8]| -> Vec<f32> {
        d.chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    };
    // positive codes in order, for the nearest search
    let codes: Vec<(u8, f32)> = (0u8..0x7f).map(|b| (b, e4m3(b))).collect();
    let encode = |x: f32| -> u8 {
        let a = x.abs();
        let (b, _) = codes
            .iter()
            .min_by(|p, q| (p.1 - a).abs().total_cmp(&(q.1 - a).abs()))
            .unwrap();
        if x < 0.0 {
            b | 0x80
        } else {
            *b
        }
    };
    let mut q: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::new();
    let mut f: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut put = |name: String, shape: Vec<usize>, v: Vec<f32>, quantize: bool| {
        if quantize && shape.len() == 2 {
            let (rows, cols) = (shape[0], shape[1]);
            let (br, bc) = (rows.div_ceil(128), cols.div_ceil(128));
            let mut scale = vec![0f32; br * bc];
            for (i, x) in v.iter().enumerate() {
                let k = (i / cols / 128) * bc + (i % cols) / 128;
                scale[k] = scale[k].max(x.abs() / 448.0);
            }
            scale.iter_mut().for_each(|s| *s = s.max(1e-12));
            let mut deq = Vec::with_capacity(v.len());
            let data: Vec<u8> = v
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let s = scale[(i / cols / 128) * bc + (i % cols) / 128];
                    let c = encode(x / s);
                    deq.push(e4m3(c) * s);
                    c
                })
                .collect();
            let sb = scale.iter().flat_map(|x| x.to_le_bytes()).collect();
            q.push((format!("{name}_scale_inv"), vec![br, bc], Dtype::F32, sb));
            q.push((name.clone(), shape.clone(), Dtype::F8_E4M3, data));
            f.push((
                name,
                shape,
                deq.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
        } else {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            q.push((name.clone(), shape.clone(), Dtype::F32, b.clone()));
            f.push((name, shape, b));
        }
    };
    let keep = |n: &str| {
        n.contains("norm")
            || n.contains("embed_tokens")
            || n.starts_with("lm_head")
            || n.contains("conv1d")
            || n.contains("in_proj_a")
            || n.contains("in_proj_b")
            || n.ends_with("mlp.gate.weight")
            || n.contains("shared_expert_gate")
    };
    for (name, t) in st.tensors() {
        let (shape, v) = (t.shape().to_vec(), widen(t.data()));
        if let Some(m) = name.strip_suffix("experts.gate_up_proj") {
            let (e, two_i, h) = (shape[0], shape[1], shape[2]);
            let i = two_i / 2;
            for x in 0..e {
                let w = &v[x * two_i * h..(x + 1) * two_i * h];
                put(
                    format!("{m}experts.{x}.gate_proj.weight"),
                    vec![i, h],
                    w[..i * h].to_vec(),
                    true,
                );
                put(
                    format!("{m}experts.{x}.up_proj.weight"),
                    vec![i, h],
                    w[i * h..].to_vec(),
                    true,
                );
            }
        } else if let Some(m) = name.strip_suffix("experts.down_proj") {
            let (e, h, i) = (shape[0], shape[1], shape[2]);
            for x in 0..e {
                let w = v[x * h * i..(x + 1) * h * i].to_vec();
                put(
                    format!("{m}experts.{x}.down_proj.weight"),
                    vec![h, i],
                    w,
                    true,
                );
            }
        } else {
            let quantize = name.ends_with(".weight") && !keep(&name);
            put(name, shape, v, quantize);
        }
    }
    for (dir, views) in [
        (
            fp8,
            q.iter()
                .map(|(n, s, d, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
                .collect::<HashMap<_, _>>(),
        ),
        (
            f32_dir,
            f.iter()
                .map(|(n, s, b)| {
                    (
                        n.clone(),
                        TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
                    )
                })
                .collect::<HashMap<_, _>>(),
        ),
    ] {
        std::fs::create_dir_all(dir).unwrap();
        safetensors::serialize_to_file(&views, &None, &dir.join("model.safetensors")).unwrap();
        std::fs::copy(src.join("config.json"), dir.join("config.json")).unwrap();
    }
}
