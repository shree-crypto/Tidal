// SPDX-License-Identifier: AGPL-3.0-only
//! End-to-end test on a tiny random Qwen3-MoE checkpoint written on the fly: pack, load, and check
//! that prefill == token-by-token decode, batched decode == sequential decode, and that the base,
//! Tidal and exact modes behave as expected. Needs no downloads, so it runs in CI.

use safetensors::tensor::{Dtype, TensorView};
use std::collections::HashMap;
use std::path::PathBuf;
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RunOpts};
use tidal_core::pack::{pack, DType};

fn rng(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    ((*s >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
}

fn tiny_checkpoint(dir: &PathBuf) {
    let (v, h, heads, kvh, hd, inter, e, layers) = (
        256usize, 128usize, 2usize, 1usize, 64usize, 64usize, 4usize, 2usize,
    );
    let mut seed = 42u64;
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, one: bool, seed: &mut u64| {
        let n: usize = shape.iter().product();
        let data: Vec<u8> = (0..n)
            .flat_map(|_| {
                let x = if one {
                    1.0 + 0.1 * rng(seed)
                } else {
                    scale * rng(seed)
                };
                half::bf16::from_f32(x).to_le_bytes()
            })
            .collect();
        tensors.push((name, shape, data));
    };
    add(
        "model.embed_tokens.weight".into(),
        vec![v, h],
        0.5,
        false,
        &mut seed,
    );
    add("lm_head.weight".into(), vec![v, h], 0.2, false, &mut seed);
    add("model.norm.weight".into(), vec![h], 0.0, true, &mut seed);
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        add(
            format!("{p}.self_attn.q_proj.weight"),
            vec![heads * hd, h],
            0.1,
            false,
            &mut seed,
        );
        add(
            format!("{p}.self_attn.k_proj.weight"),
            vec![kvh * hd, h],
            0.1,
            false,
            &mut seed,
        );
        add(
            format!("{p}.self_attn.v_proj.weight"),
            vec![kvh * hd, h],
            0.1,
            false,
            &mut seed,
        );
        add(
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, heads * hd],
            0.1,
            false,
            &mut seed,
        );
        add(
            format!("{p}.self_attn.q_norm.weight"),
            vec![hd],
            0.0,
            true,
            &mut seed,
        );
        add(
            format!("{p}.self_attn.k_norm.weight"),
            vec![hd],
            0.0,
            true,
            &mut seed,
        );
        add(
            format!("{p}.input_layernorm.weight"),
            vec![h],
            0.0,
            true,
            &mut seed,
        );
        add(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            0.0,
            true,
            &mut seed,
        );
        add(
            format!("{p}.mlp.gate.weight"),
            vec![e, h],
            0.3,
            false,
            &mut seed,
        );
        for x in 0..e {
            add(
                format!("{p}.mlp.experts.{x}.gate_proj.weight"),
                vec![inter, h],
                0.1,
                false,
                &mut seed,
            );
            add(
                format!("{p}.mlp.experts.{x}.up_proj.weight"),
                vec![inter, h],
                0.1,
                false,
                &mut seed,
            );
            add(
                format!("{p}.mlp.experts.{x}.down_proj.weight"),
                vec![h, inter],
                0.1,
                false,
                &mut seed,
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
    let cfg = serde_json::json!({
        "model_type": "qwen3_moe", "vocab_size": v, "hidden_size": h, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kvh, "head_dim": hd, "num_experts": e,
        "num_experts_per_tok": 2, "moe_intermediate_size": inter, "norm_topk_prob": true,
        "rope_theta": 1000000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "max_position_embeddings": 512
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
}

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() <= tol * (1.0 + x.abs()))
}

#[test]
fn tiny_model_end_to_end() {
    let root = std::env::temp_dir().join(format!("tidal-e2e-{}", std::process::id()));
    let src = root.join("src");
    let out = root.join("pack");
    std::fs::create_dir_all(&src).unwrap();
    tiny_checkpoint(&src);
    pack(&src, &out, DType::Q8).unwrap();
    let m = Model::load(&out, 64 << 20, 2, true).unwrap();
    let toks: Vec<u32> = (0..12).map(|i| (i * 37 % 256) as u32).collect();
    for (mode, kv) in [
        (Precision::Full, KvMode::F32),
        (Precision::Base, KvMode::Q4),
    ] {
        let opts = RunOpts {
            decode: mode,
            prefill_full: mode == Precision::Full,
            ..Default::default()
        };
        // prefill all at once vs one token at a time
        let mut s1 = m.new_session(kv);
        let all = m.forward(&mut s1, &toks, &opts, true);
        let mut s2 = m.new_session(kv);
        let mut step = Vec::new();
        for &t in &toks {
            step.extend(m.forward(&mut s2, &[t], &opts, false));
        }
        assert!(
            close(&all, &step, 1e-3),
            "{mode:?}: prefill and decode differ"
        );
        // batched decode of two sessions == sequential decode
        let mut a = m.new_session(kv);
        let mut b = m.new_session(kv);
        let la = m.forward(&mut a, &toks[..6], &opts, false);
        let lb = m.forward(&mut b, &toks[6..], &opts, false);
        let (ta, tb) = (argmax(&la), argmax(&lb));
        let mut a2 = m.new_session(kv);
        let mut b2 = m.new_session(kv);
        m.forward(&mut a2, &toks[..6], &opts, false);
        m.forward(&mut b2, &toks[6..], &opts, false);
        let seq_a = m.forward(&mut a2, &[ta], &opts, false);
        let seq_b = m.forward(&mut b2, &[tb], &opts, false);
        let mut ss = [&mut a, &mut b];
        let bat = m.forward_batch(&mut ss, &[(0, ta), (1, tb)], &opts, false);
        assert!(
            close(&bat[0], &seq_a, 1e-4) && close(&bat[1], &seq_b, 1e-4),
            "{mode:?}: batch differs"
        );
    }
    // Tidal decode with zero budget never reads the SSD
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        budget_bytes: 0,
        lookahead: false,
        refine_top: 2,
    };
    let mut s = m.new_session(KvMode::Q4);
    let before = m
        .store
        .stats
        .bytes_read
        .load(std::sync::atomic::Ordering::Relaxed);
    for &t in &toks {
        m.forward(&mut s, &[t], &opts, false);
    }
    assert_eq!(
        m.store
            .stats
            .bytes_read
            .load(std::sync::atomic::Ordering::Relaxed),
        before
    );
    std::fs::remove_dir_all(&root).ok();
}
