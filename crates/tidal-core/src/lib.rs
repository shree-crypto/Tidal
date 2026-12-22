// SPDX-License-Identifier: AGPL-3.0-only
//! Tidal: CPU inference for mixture-of-experts models with RAM-resident 2-bit base planes and
//! SSD-resident 2-bit refinement planes read under a per-token budget.

pub mod config;
pub mod dio;
pub mod ggml;
#[cfg(all(feature = "hf3fs", target_os = "linux"))]
pub mod hf3fs;
pub mod kv;
pub mod model;
pub mod pack;
#[cfg(all(feature = "pjrt", target_os = "linux"))]
pub mod pjrt;
pub mod quant;
pub mod sched;
pub mod store;
