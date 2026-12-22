# CPU, GPU and NPU

Status: CPU is built and measured. GPU and NPU paths are a plan, checked against what exists
today; nothing here has been run on a GPU or NPU yet.

## The first target laptop

AMD Ryzen AI 5 330 (for example the ASUS Vivobook S14): 4 Zen 5 cores, Radeon 820M iGPU (2 compute units),
XDNA 2 NPU (up to 50 TOPS), 16 GB LPDDR5X shared by all three (AMD's spec sheet).

All three units read weights from the same memory. Token-by-token decode is limited by memory
bandwidth, not compute, so running CPU, iGPU and NPU at once does not make one stream of tokens
faster: they share one memory bus. The llama.cpp XDNA2 fork reports the same thing on a Ryzen AI 9
365 (its numbers, not measured by us): the NPU wins on prompts (560 vs 528 tok/s for Vulkan, at half the power) and loses on
generation (19 vs 24 tok/s), and keeps decode and mixture-of-experts layers on the CPU because the
cores read DRAM faster (~70 GB/s) than the NPU (~53 GB/s).
Source: github.com/mistrjirka/llama.cpp-xdna2 (README benchmarks).

So for this laptop:

| Work | Best unit | Why |
|---|---|---|
| Decode (one token at a time) | CPU | bandwidth-bound; Tidal's gain here is reading fewer bytes |
| Prompt processing (prefill) | NPU or iGPU | compute-bound; frees the CPU, lower power |
| Several agents decoding at once | CPU, batched | batching turns bandwidth-bound work into compute-bound work |
| Refinement reads from SSD | DMA, overlapped | already off the compute path |

## What exists to build on

| Unit | Runtime | Notes |
|---|---|---|
| iGPU | llama.cpp ggml Vulkan backend (MIT) | Windows and Linux; same ggml as the CPU kernels Tidal already links |
| iGPU | ROCm / HIP (FastFlowLM hip-ep) | Strix Point/Halo listed; 820M support unclear |
| NPU | FastFlowLM (open NPU backend, MoE support) | Windows and Linux (kernel 7.0+ amdxdna) |
| NPU | Ryzen AI Software / ONNX Runtime GenAI | Windows; needs AMD-converted ONNX models |
| NPU | llama.cpp-xdna2 fork | Linux only; prompt matmuls on the NPU |
| Data-center GPU | ggml CUDA backend | same op set as Vulkan |

## Plan

1. Measure first (in the PC kit): llama.cpp CPU vs llama.cpp Vulkan on the 820M for the same
   OLMoE model. If the iGPU does not beat the CPU on prompts, the GPU path is not worth building
   for this laptop. On larger iGPUs (880M/890M) and discrete GPUs it will be.
2. GPU prefill through ggml: Tidal already calls ggml's CPU kernels for dense weights
   (`crates/tidal-core/src/ggml.rs`). The next step is to hand prefill matmuls to a ggml backend
   (Vulkan, CUDA) and keep decode on the CPU, with the CPU path as the fallback when no device
   is found.
3. NPU prefill: either FastFlowLM's open kernels or the XDNA2 ggml backend, behind the same
   interface as step 2. Windows needs the FastFlowLM route.
4. Data-center GPUs: the same split, with the base planes in VRAM and refinement planes streamed
   from host RAM or NVMe. This is where Tidal's byte savings should matter most.

None of steps 2–4 is done. They will be labelled untested until run on real hardware.

## TPU, Trainium and Inferentia (built, untested)

Google TPUs and AWS Trainium/Inferentia both ship a PJRT plugin (OpenXLA's accelerator plugin C
API): `libtpu.so` for TPUs, the Neuron PJRT plugin for Trainium/Inferentia. Tidal's `pjrt` feature
(Linux) loads a plugin at run time, creates a client, uploads the dense weights once and compiles
each dense matmul as a small StableHLO program; experts and Tidal's tiering stay on the host.

    cargo build --release -p tidal-cli --features pjrt
    tidal devices --pjrt /path/to/libtpu.so
    tidal run --pack olmoe.tidal --pjrt /path/to/libtpu.so --prompt "..."

This is a first step: it builds in CI, but has not run on a TPU or a Neuron device, and the weights
go up as f32. Next: bf16 weights on the device, experts on the device with base planes resident in
HBM and refinement planes streamed from host memory or NVMe, and a costed cloud test (TPU v5e or
inf2) before any paid run.

## Storage: DeepSeek 3FS (built, untested)

3FS is a distributed file system on NVMe and RDMA for clusters. A pack stored on a 3FS FUSE mount
already works with Tidal's normal readers. The `hf3fs` feature (Linux) adds a reader that uses
3FS's user-space ring I/O (USRBIO) for refinement planes: `TIDAL_IO=3fs`, client library from
`TIDAL_3FS_LIB` (default `libhf3fs_api_shared.so`). It fits the data-center tier (shared refinement
planes and KV snapshots across many machines), not the Windows laptop.
