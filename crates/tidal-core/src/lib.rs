// SPDX-License-Identifier: AGPL-3.0-only
//! Tidal: CPU inference for mixture-of-experts models with RAM-resident 2-bit base planes and
//! SSD-resident 2-bit refinement planes read under a per-token budget.
//!
//! Every expert weight is stored as two 2-bit planes: the base plane stays in RAM and gives an
//! approximate weight, base plus refinement plane gives the exact asymmetric 4-bit value. While
//! decoding, the router's top experts run refined when their refinement plane is cached;
//! otherwise they run on the base plane and a read is queued within the token's byte budget.
//! `docs/DESIGN.md` in the repository describes the format and policy in full.
//!
//! Modules, in the order data flows through them:
//!
//! - [`config`]: model hyperparameters read from a Hugging Face `config.json`.
//! - [`pack`]: converts a checkpoint into a pack (`base.bin`, `low.bin`, `dense.bin`, `tidal.json`)
//!   and reads pack metadata.
//! - [`quant`]: the nested 2+2-bit and Q8 formats and the SIMD matrix-vector kernels.
//! - [`panel`]: the same weights with 16 rows interleaved, and the kernels most products run on.
//! - [`pool`]: the thread pool of the forward pass.
//! - [`ggml`]: llama.cpp's ggml Q4_K / Q8_0 / Q6_K kernels for dense weights.
//! - [`dio`], [`store`]: unbuffered SSD reads and the refinement-plane cache ([`store::ExpertStore`]).
//! - [`kv`]: the f32 or 4-bit KV cache and shared prompt-prefix blocks.
//! - [`profile`]: per-expert base tables and error scores (`profile.bin`, from PagedMoE).
//! - [`bundles`]: channel bundles, partial refinement of an expert along its channels.
//! - [`model`]: the forward pass ([`model::Model`]).
//! - `refine`: the per-token refinement policy, the same for the CPU and the GPU: which experts
//!   run refined, what is read within the budget, and the counters.
//! - [`sched`]: several agents on one model, with KV spill and memory lending on pause.
//! - [`spec`]: guessing tokens ahead, several per pass, when it pays.
//! - [`stage`]: one model split into layer-range stages in separate processes or machines,
//!   with per-stage KV, checkpoints, replay on peer loss and an at-most-once action journal.
//! - `pjrt`, `hf3fs` (Linux, behind the `pjrt` and `hf3fs` features): accelerator plugins and the
//!   DeepSeek 3FS reader; both untested on real devices.
//!
//! Typical use, as in the `tidal` command: [`pack::pack_with`] once, then [`model::Model::load`],
//! [`model::Model::new_session`] and [`model::Model::forward`] for each step.

#[cfg(target_arch = "x86_64")]
mod attn;
pub mod bundles;
pub mod config;
pub mod dio;
#[cfg(any(feature = "gpu-any", feature = "npu"))]
pub mod experts_gpu;
pub mod ggml;
#[cfg(feature = "ggml-gpu")]
pub mod ggml_gpu;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "ggml-gpu")]
pub mod gpu_graph;
#[cfg(all(feature = "hf3fs", target_os = "linux"))]
pub mod hf3fs;
pub mod kv;
pub mod model;
#[cfg(feature = "npu")]
pub mod npu;
pub mod pack;
pub mod panel;
#[cfg(all(feature = "pjrt", target_os = "linux"))]
pub mod pjrt;
pub mod pool;
pub mod power;
pub mod profile;
pub mod quant;
mod refine;
pub mod sched;
pub mod spec;
pub mod stage;
pub mod store;
