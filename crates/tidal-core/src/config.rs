// SPDX-License-Identifier: AGPL-3.0-only
//! Model configuration, read from a Hugging Face `config.json`.
//! Supported families: OLMoE (`olmoe`), Qwen3-MoE (`qwen3_moe`), Mixtral (`mixtral`).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// How the attention block normalises q and k before RoPE.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum QkNorm {
    /// No q/k normalisation (Mixtral).
    None,
    /// RMSNorm over the whole projected q (and k) vector (OLMoE).
    Full,
    /// RMSNorm over each head separately (Qwen3-MoE).
    PerHead,
}

/// How the router turns its logits into the top-k (expert, weight) pairs.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Routing {
    /// softmax over all experts, take top-k, optionally renormalise (OLMoE, Qwen3-MoE).
    SoftmaxTopK {
        /// Rescale the chosen top-k weights so they sum to 1.
        renorm: bool,
    },
    /// take top-k logits, softmax over the chosen ones (Mixtral).
    TopKSoftmax,
}

/// The parts of a model's architecture Tidal needs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Hugging Face `model_type`
    pub family: String,
    /// Vocabulary size (rows of the embedding table).
    pub vocab: usize,
    /// Hidden (residual stream) size.
    pub hidden: usize,
    /// Number of decoder layers.
    pub layers: usize,
    /// Number of attention (query) heads.
    pub heads: usize,
    /// Number of key/value heads (equal to `heads` without grouped-query attention).
    pub kv_heads: usize,
    /// Size of one attention head.
    pub head_dim: usize,
    /// Experts per MoE layer.
    pub experts: usize,
    /// Experts the router picks per token.
    pub top_k: usize,
    /// expert intermediate size
    pub inter: usize,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// Epsilon added inside every RMSNorm.
    pub rms_eps: f32,
    /// Where q/k normalisation is applied, if at all.
    pub qk_norm: QkNorm,
    /// Router softmax/top-k order.
    pub routing: Routing,
    /// The output head reuses the embedding table (no separate `lm_head`).
    pub tie_embeddings: bool,
    /// end-of-sequence token ids
    pub eos: Vec<u32>,
    /// `max_position_embeddings`
    pub max_ctx: usize,
}

fn experts_of(v: &Value) -> Result<usize> {
    get_usize(v, "num_experts").or_else(|_| get_usize(v, "num_local_experts"))
}

fn get_usize(v: &Value, k: &str) -> Result<usize> {
    v.get(k)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .with_context(|| format!("config.json: missing {k}"))
}

impl ModelConfig {
    /// Read a Hugging Face `config.json`; fails for unsupported families or features.
    pub fn from_hf(v: &Value) -> Result<Self> {
        let family = v
            .get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let hidden = get_usize(v, "hidden_size")?;
        let heads = get_usize(v, "num_attention_heads")?;
        let kv_heads = v
            .get("num_key_value_heads")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(heads);
        let head_dim = v
            .get("head_dim")
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(hidden / heads);
        let eos = match v.get("eos_token_id") {
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as u32)
                .collect(),
            Some(x) => x.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            None => vec![],
        };
        let rope_theta = v
            .get("rope_theta")
            .or_else(|| v.get("rope_parameters").and_then(|r| r.get("rope_theta")))
            .and_then(|x| x.as_f64())
            .unwrap_or(10000.0) as f32;
        let rope_type = v
            .get("rope_scaling")
            .or_else(|| v.get("rope_parameters"))
            .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
            .and_then(|x| x.as_str())
            .unwrap_or("default");
        if rope_type != "default" {
            bail!("rope type {rope_type:?} is not supported yet");
        }
        let tie = v
            .get("tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let max_ctx = v
            .get("max_position_embeddings")
            .and_then(|x| x.as_u64())
            .unwrap_or(4096) as usize;
        let (experts, top_k, inter, qk_norm, routing, rms_eps) = match family.as_str() {
            "olmoe" => (
                experts_of(v)?,
                get_usize(v, "num_experts_per_tok")?,
                get_usize(v, "intermediate_size")?,
                QkNorm::Full,
                Routing::SoftmaxTopK {
                    renorm: v
                        .get("norm_topk_prob")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false),
                },
                v.get("rms_norm_eps")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1e-5) as f32,
            ),
            "qwen3_moe" => (
                experts_of(v)?,
                get_usize(v, "num_experts_per_tok")?,
                get_usize(v, "moe_intermediate_size")?,
                QkNorm::PerHead,
                Routing::SoftmaxTopK {
                    renorm: v
                        .get("norm_topk_prob")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(true),
                },
                v.get("rms_norm_eps")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1e-6) as f32,
            ),
            "mixtral" => (
                experts_of(v)?,
                get_usize(v, "num_experts_per_tok")?,
                get_usize(v, "intermediate_size")?,
                QkNorm::None,
                Routing::TopKSoftmax,
                v.get("rms_norm_eps")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1e-5) as f32,
            ),
            other => {
                bail!("unsupported model_type {other:?} (supported: olmoe, qwen3_moe, mixtral)")
            }
        };
        if family == "qwen3_moe" {
            // Qwen3-MoE checkpoints with dense layers mixed in are not supported yet.
            let sparse_step = v
                .get("decoder_sparse_step")
                .and_then(|x| x.as_u64())
                .unwrap_or(1);
            let mlp_only: usize = v
                .get("mlp_only_layers")
                .and_then(|x| x.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            if sparse_step != 1 || mlp_only != 0 {
                bail!("qwen3_moe with dense layers (decoder_sparse_step != 1 or mlp_only_layers) is not supported");
            }
        }
        Ok(Self {
            family,
            vocab: get_usize(v, "vocab_size")?,
            hidden,
            layers: get_usize(v, "num_hidden_layers")?,
            heads,
            kv_heads,
            head_dim,
            experts,
            top_k,
            inter,
            rope_theta,
            rms_eps,
            qk_norm,
            routing,
            tie_embeddings: tie,
            eos,
            max_ctx,
        })
    }

    /// Width of the projected queries (heads x head_dim).
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    /// Width of the projected keys and values (kv_heads x head_dim).
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Names of the three expert matrices (gate, up, down) for one expert in the HF checkpoint.
    pub fn expert_names(&self, l: usize, e: usize) -> [String; 3] {
        if self.family == "mixtral" {
            let p = format!("model.layers.{l}.block_sparse_moe.experts.{e}");
            [
                format!("{p}.w1.weight"),
                format!("{p}.w3.weight"),
                format!("{p}.w2.weight"),
            ]
        } else {
            let p = format!("model.layers.{l}.mlp.experts.{e}");
            [
                format!("{p}.gate_proj.weight"),
                format!("{p}.up_proj.weight"),
                format!("{p}.down_proj.weight"),
            ]
        }
    }
    /// Name of layer `l`'s router weight in the HF checkpoint.
    pub fn router_name(&self, l: usize) -> String {
        if self.family == "mixtral" {
            format!("model.layers.{l}.block_sparse_moe.gate.weight")
        } else {
            format!("model.layers.{l}.mlp.gate.weight")
        }
    }
}
