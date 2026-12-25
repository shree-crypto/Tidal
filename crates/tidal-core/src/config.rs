// SPDX-License-Identifier: AGPL-3.0-only
//! Model configuration, read from a Hugging Face `config.json`.
//! Supported families: OLMoE (`olmoe`), Qwen3-MoE (`qwen3_moe`), Mixtral (`mixtral`), and on the
//! GPU Qwen3.5/3.6-MoE (`qwen3_5_moe`).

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

/// Linear attention (a gated delta net, as in Qwen3.5/3.6): its sizes.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LinearAttn {
    /// query and key heads
    pub k_heads: usize,
    /// value heads (a multiple of `k_heads`)
    pub v_heads: usize,
    /// size of each query/key head, and of each value head (equal)
    pub head_dim: usize,
    /// width of the short convolution over the projected q, k and v
    pub conv: usize,
}

impl LinearAttn {
    /// Channels of the convolution: q, k and v side by side.
    pub fn conv_dim(&self) -> usize {
        (2 * self.k_heads + self.v_heads) * self.head_dim
    }
    /// Width of the value (and output gate) projection.
    pub fn v_dim(&self) -> usize {
        self.v_heads * self.head_dim
    }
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
    /// Every `full_every`-th layer (counting from 1) has attention; the others linear attention
    /// (`linear`). 0: attention in every layer.
    #[serde(default)]
    pub full_every: usize,
    /// Linear attention's sizes, for models that have it.
    #[serde(default)]
    pub linear: Option<LinearAttn>,
    /// Leading dimensions of each head that RoPE rotates; 0: all of them.
    #[serde(default)]
    pub rot_dim: usize,
    /// Attention's output is gated per head by a sigmoid of a second half of the q projection.
    #[serde(default)]
    pub attn_gate: bool,
    /// Intermediate size of an expert every token uses, beside the routed ones (0: none).
    #[serde(default)]
    pub shared_inter: usize,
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
        if family == "qwen3_5_moe" {
            // the text model's settings sit under text_config; the rest is the vision tower
            let mut t = v
                .get("text_config")
                .context("config.json: missing text_config")?
                .clone();
            let o = t.as_object_mut().context("config.json: text_config")?;
            o.insert("model_type".into(), "qwen3_5_moe_text".into());
            if let Some(tie) = v.get("tie_word_embeddings") {
                o.entry("tie_word_embeddings").or_insert(tie.clone());
            }
            let mut c = Self::from_hf(&t)?;
            c.family = family;
            return Ok(c);
        }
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
            "qwen3_5_moe_text" => (
                experts_of(v)?,
                get_usize(v, "num_experts_per_tok")?,
                get_usize(v, "moe_intermediate_size")?,
                QkNorm::PerHead,
                Routing::SoftmaxTopK { renorm: true },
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
        let hybrid = family == "qwen3_5_moe_text";
        let (full_every, linear, rot_dim, attn_gate, shared_inter) = if hybrid {
            let full_every = match v.get("layer_types").and_then(|x| x.as_array()) {
                Some(t) => {
                    let full: Vec<bool> = t
                        .iter()
                        .map(|x| x.as_str() == Some("full_attention"))
                        .collect();
                    // the layouts Qwen3.5/3.6 ship: attention every n-th layer
                    let n = full.iter().position(|&f| f).map_or(0, |i| i + 1);
                    if n == 0
                        || full
                            .iter()
                            .enumerate()
                            .any(|(i, &f)| f != (i + 1).is_multiple_of(n))
                    {
                        bail!("layer_types other than attention in every n-th layer are not supported");
                    }
                    n
                }
                None => v
                    .get("full_attention_interval")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(4) as usize,
            };
            let lin = LinearAttn {
                k_heads: get_usize(v, "linear_num_key_heads")?,
                v_heads: get_usize(v, "linear_num_value_heads")?,
                head_dim: get_usize(v, "linear_key_head_dim")?,
                conv: get_usize(v, "linear_conv_kernel_dim")?,
            };
            if get_usize(v, "linear_value_head_dim")? != lin.head_dim
                || !lin.v_heads.is_multiple_of(lin.k_heads)
            {
                bail!("linear attention needs equal key and value head sizes, and value heads a multiple of key heads");
            }
            let partial = v
                .get("partial_rotary_factor")
                .or_else(|| {
                    v.get("rope_parameters")
                        .and_then(|r| r.get("partial_rotary_factor"))
                })
                .and_then(|x| x.as_f64())
                .unwrap_or(0.25);
            let gate = v
                .get("attn_output_gate")
                .and_then(|x| x.as_bool())
                .unwrap_or(true);
            let shared = v
                .get("shared_expert_intermediate_size")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize;
            (
                full_every,
                Some(lin),
                (head_dim as f64 * partial) as usize,
                gate,
                shared,
            )
        } else {
            (0, None, 0, false, 0)
        };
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
            full_every,
            linear,
            rot_dim,
            attn_gate,
            shared_inter,
        })
    }

    /// Whether layer `l` has linear attention (else attention).
    pub fn is_linear(&self, l: usize) -> bool {
        self.linear.is_some() && self.full_every > 0 && !(l + 1).is_multiple_of(self.full_every)
    }

    /// The model has layers or parts only the GPU's forward pass runs (linear attention, gated
    /// attention, partial RoPE, a shared expert).
    pub fn gpu_only(&self) -> bool {
        self.linear.is_some()
            || self.attn_gate
            || self.shared_inter > 0
            || (self.rot_dim != 0 && self.rot_dim != self.head_dim)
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
            let p = format!("{}layers.{l}.mlp.experts.{e}", self.prefix());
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
            format!("{}layers.{l}.mlp.gate.weight", self.prefix())
        }
    }

    /// Where the text model's tensors are in the HF checkpoint.
    pub fn prefix(&self) -> &'static str {
        if self.family == "qwen3_5_moe" {
            "model.language_model."
        } else {
            "model."
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn qwen() -> Value {
        json!({
            "model_type": "qwen3_moe", "vocab_size": 1000, "hidden_size": 256,
            "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
            "head_dim": 64, "num_experts": 16, "num_experts_per_tok": 4,
            "moe_intermediate_size": 128, "eos_token_id": [7, 9]
        })
    }

    #[test]
    fn qwen3_moe() {
        let c = ModelConfig::from_hf(&qwen()).unwrap();
        assert_eq!((c.vocab, c.hidden, c.layers), (1000, 256, 4));
        assert_eq!((c.heads, c.kv_heads, c.head_dim), (8, 2, 64));
        assert_eq!((c.experts, c.top_k, c.inter), (16, 4, 128));
        assert_eq!((c.q_dim(), c.kv_dim()), (512, 128));
        assert_eq!(c.qk_norm, QkNorm::PerHead);
        assert_eq!(c.routing, Routing::SoftmaxTopK { renorm: true });
        assert_eq!(c.eos, vec![7, 9]);
        assert_eq!(c.rms_eps, 1e-6);
        assert_eq!(c.rope_theta, 10000.0);
        assert_eq!(c.max_ctx, 4096);
        assert!(!c.tie_embeddings);
        assert_eq!(
            c.expert_names(2, 5),
            [
                "model.layers.2.mlp.experts.5.gate_proj.weight".to_string(),
                "model.layers.2.mlp.experts.5.up_proj.weight".to_string(),
                "model.layers.2.mlp.experts.5.down_proj.weight".to_string(),
            ]
        );
        assert_eq!(c.router_name(3), "model.layers.3.mlp.gate.weight");
    }

    #[test]
    fn olmoe_defaults() {
        let c = ModelConfig::from_hf(&json!({
            "model_type": "olmoe", "vocab_size": 50, "hidden_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_experts": 8,
            "num_experts_per_tok": 2, "intermediate_size": 64, "eos_token_id": 3,
            "rope_theta": 500000.0
        }))
        .unwrap();
        // kv heads default to heads, head_dim to hidden / heads
        assert_eq!((c.kv_heads, c.head_dim), (4, 32));
        assert_eq!(c.qk_norm, QkNorm::Full);
        assert_eq!(c.routing, Routing::SoftmaxTopK { renorm: false });
        assert_eq!(c.eos, vec![3]);
        assert_eq!(c.rms_eps, 1e-5);
        assert_eq!(c.rope_theta, 500000.0);
    }

    #[test]
    fn mixtral_names_and_routing() {
        let c = ModelConfig::from_hf(&json!({
            "model_type": "mixtral", "vocab_size": 50, "hidden_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 1,
            "num_local_experts": 8, "num_experts_per_tok": 2, "intermediate_size": 64,
            "tie_word_embeddings": true, "max_position_embeddings": 32768,
            "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"}
        }))
        .unwrap();
        assert_eq!(c.experts, 8);
        assert_eq!(c.qk_norm, QkNorm::None);
        assert_eq!(c.routing, Routing::TopKSoftmax);
        assert!(c.tie_embeddings);
        assert!(c.eos.is_empty());
        assert_eq!(c.max_ctx, 32768);
        assert_eq!(c.rope_theta, 1e6);
        assert_eq!(
            c.expert_names(0, 1)[2],
            "model.layers.0.block_sparse_moe.experts.1.w2.weight"
        );
        assert_eq!(
            c.router_name(1),
            "model.layers.1.block_sparse_moe.gate.weight"
        );
    }

    #[test]
    fn rejects_what_the_engine_cannot_run() {
        let err = |v: Value| ModelConfig::from_hf(&v).unwrap_err().to_string();
        let mut v = qwen();
        v["model_type"] = json!("llama");
        assert!(err(v).contains("unsupported model_type"));
        let mut v = qwen();
        v["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0});
        assert!(err(v).contains("rope type"));
        let mut v = qwen();
        v["decoder_sparse_step"] = json!(2);
        assert!(err(v).contains("dense layers"));
        let mut v = qwen();
        v["mlp_only_layers"] = json!([0]);
        assert!(err(v).contains("dense layers"));
        let mut v = qwen();
        v.as_object_mut().unwrap().remove("vocab_size");
        assert!(err(v).contains("missing vocab_size"));
        let mut v = qwen();
        v.as_object_mut().unwrap().remove("num_experts");
        assert!(err(v).contains("num_local_experts"));
    }

    #[test]
    fn round_trips_through_serde() {
        let c = ModelConfig::from_hf(&qwen()).unwrap();
        let back: ModelConfig = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(back.routing, c.routing);
        assert_eq!(back.eos, c.eos);
    }

    #[test]
    fn reads_qwen3_6_moe() {
        // the text part of Qwen3.6-35B-A3B's config.json
        let v = json!({
            "model_type": "qwen3_5_moe", "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen3_5_moe_text", "vocab_size": 248320, "hidden_size": 2048,
                "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
                "head_dim": 256, "attn_output_gate": true, "full_attention_interval": 4,
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_value_head_dim": 128, "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512, "num_experts": 256,
                "num_experts_per_tok": 8, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
                "max_position_embeddings": 262144,
                "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}
            }
        });
        let c = ModelConfig::from_hf(&v).unwrap();
        assert_eq!(c.family, "qwen3_5_moe");
        assert_eq!(
            (c.hidden, c.layers, c.experts, c.top_k, c.inter),
            (2048, 40, 256, 8, 512)
        );
        assert_eq!((c.rot_dim, c.shared_inter, c.full_every), (64, 512, 4));
        assert!(c.attn_gate && c.gpu_only());
        assert_eq!(c.rope_theta, 1e7);
        let lin = c.linear.unwrap();
        assert_eq!((lin.conv_dim(), lin.v_dim()), (8192, 4096));
        assert!(c.is_linear(0) && c.is_linear(2) && !c.is_linear(3) && !c.is_linear(39));
        assert_eq!(
            c.router_name(5),
            "model.language_model.layers.5.mlp.gate.weight"
        );
    }
}
