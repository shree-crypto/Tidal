// SPDX-License-Identifier: AGPL-3.0-only
//! What the forward pass asks of a GPU expert backend. Two backends implement it: llama.cpp's
//! ggml (Vulkan or CUDA, `ggml_gpu.rs`) and wgpu (Vulkan, DirectX 12, Metal, `gpu/`).

use crate::pack::expert_mats;
use anyhow::Result;

/// One expert to run in a layer: its id, how many tokens, its base planes and, if refined, its
/// low planes. Its input rows are consecutive in the `x` given to `run_layer`.
pub struct Job<'a> {
    pub expert: usize,
    pub tokens: usize,
    pub base: &'a [u8],
    pub low: Option<&'a [u8]>,
}

/// Shape of the expert store, as a backend needs it.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub layers: usize,
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub base_rec: usize,
    pub low_payload: usize,
    /// byte offsets of gate, up, down inside one expert's base record and low record
    pub eoff_base: [usize; 3],
    pub eoff_low: [usize; 3],
}

impl Shape {
    /// The shape of a whole model's experts.
    pub fn new(layers: usize, experts: usize, hidden: usize, inter: usize) -> Self {
        let mats = expert_mats(hidden, inter);
        Self {
            layers,
            experts,
            hidden,
            inter,
            base_rec: mats[2].base.end,
            low_payload: mats[2].low.end,
            eoff_base: std::array::from_fn(|k| mats[k].base.start),
            eoff_low: std::array::from_fn(|k| mats[k].low.start),
        }
    }
}

pub trait ExpertGpu: Send + Sync {
    /// the device, for logs and reports
    fn info(&self) -> &str;
    /// Run every job of layer `l` (gate, up, SiLU, down) and return each input row's output,
    /// in the order of `x`: `[sum of tokens, hidden]`.
    fn run_layer(&self, l: usize, jobs: &[Job], x: &[f32]) -> Result<Vec<f32>>;
    /// expert copies made to the GPU since start (cache misses)
    fn uploads(&self) -> u64;
}

/// Every GPU the built backends can use.
pub fn adapters() -> Vec<String> {
    #[allow(unused_mut)]
    let mut v: Vec<String> = Vec::new();
    #[cfg(feature = "ggml-gpu")]
    v.extend(
        crate::ggml_gpu::devices()
            .into_iter()
            .map(|d| format!("ggml {d}")),
    );
    #[cfg(feature = "gpu")]
    v.extend(
        crate::gpu::adapters()
            .into_iter()
            .map(|d| format!("wgpu {d}")),
    );
    v
}
