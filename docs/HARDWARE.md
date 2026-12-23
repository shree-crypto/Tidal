# CPU, GPU and NPU

Status: CPU is built and measured. GPU experts are built and checked on a software Vulkan driver,
not yet on a real GPU. NPU prompt reading is built and checked on an emulated NPU, not yet on a
real one.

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

## GPU experts (built, checked on software Vulkan only)

Two GPU backends run the experts; dense weights and attention stay on the CPU for now.

### llama.cpp's own GPU code (default)

    cargo build --release -p tidal-cli --features vulkan     # or cuda (CUDA toolkit needed)
    tidal devices --gpu
    tidal run --pack olmoe.tidal --gpu on --prompt "..."

This links llama.cpp's ggml (vendor/ggml, MIT, same commit as the CPU kernels) with its Vulkan or
CUDA backend and runs each MoE layer as the same graph llama.cpp builds: `mul_mat_id` over a bank of
experts, `swiglu`, `mul_mat_id`. The GPU kernels are llama.cpp's, not Tidal's.

- Tidal's nested planes convert exactly to ggml's Q4_1 blocks: a refined expert is
  `m + (4 hi + lo) s` (Q4_1 with scale s), a base-only expert is `m + (4 hi + 1.5) s` (Q4_1 with
  scale 4s and min m + 1.5s, rounded to f16). So the GPU keeps a cache of converted experts,
  `--gpu-slots` of them (at least one layer's worth; OLMoE: 3.9 MB each), least recently used
  out, like llama.cpp's own MoE cache (`--moe-cache-mib`). Refinement still follows Tidal's
  budget: a refined and a base-only copy of an expert are separate cache entries.
- ggml quantizes activations to 8 bits on the GPU, as Tidal's CPU kernels do.
- Building the Vulkan backend downloads Shaderc and its dependencies (llama.cpp compiles its
  shaders at run time); `GGML_VULKAN_SHADERC_SOURCE_DIR` points at a local checkout for offline
  builds. ggml hides CPU-type Vulkan devices such as Mesa's lavapipe unless
  `GGML_VK_VISIBLE_DEVICES=0` is set.
- CUDA builds in CI (one architecture, `TIDAL_CUDA_ARCH`) but has never run on an NVIDIA GPU.

### Tidal's wgpu shaders

    cargo build --release -p tidal-cli --features gpu
    tidal run --pack olmoe.tidal --gpu on --gpu-backend wgpu --prompt "..."

This runs every expert matmul (gate, up, SiLU, down) on the GPU through wgpu, which talks to
Vulkan on Linux and Windows, DirectX 12 on Windows and Metal on macOS. The shaders are WGSL compiled
at run time, so no GPU SDK is needed to build. Each layer's experts go in one GPU submission.

- Base planes are uploaded once (2 GB for OLMoE) and stay on the GPU.
- Refinement planes still come from Tidal's RAM cache and the SSD, under the same per-token budget,
  and are copied into `--gpu-slots` slots on the GPU (default 128, about 1.5 MB each for OLMoE).
  When every slot is in use, an expert runs on its base plane, as on the CPU.
- Activations stay f32 on the GPU (the CPU uses int8), so GPU results are slightly closer to the
  original model. Attention, norms and dense weights stay on the CPU.
- `--gpu-share 0.5` splits each layer's experts: the ones with the most tokens go to the GPU and
  the CPU runs the rest at the same time (default 1: all on the GPU). On a shared-memory iGPU both
  units read the same memory, so the best share has to be measured on the machine.
- If the GPU fails, Tidal prints one warning and uses the CPU.

Checked here, for both backends: a model test (GPU vs CPU on a tiny model) and OLMoE parity (see
RESULTS.md), on Mesa's lavapipe; also a kernel test (wgpu) and a Q4_1 conversion test (ggml). CI runs the same tests on lavapipe and
builds the Windows binary with both backends.

Not known yet: the speed on a real GPU. On the Radeon 820M the GPU shares memory with the CPU, so
the base planes are held twice (about 2 GB more RAM), and decode may not beat the CPU, since both
read the same memory. The PC kit's `gpu` step measures this. GPU scratch buffers are reused between calls
(on lavapipe this cut the GPU model test from 1.75 s to 0.26 s).

### Whole forward pass on the GPU (`--gpu-graph on`, ggml builds)

    tidal run --pack olmoe.tidal --gpu-graph on --gpu-ctx 4096 --prompt "..."

The per-layer paths above wait on the GPU several times per layer (inputs, compute, read-back,
expert uploads), while llama.cpp runs a token as one graph and waits once. `--gpu-graph` does what
llama.cpp does: attention (flash attention, KV cache on the GPU), norms, router and experts of every
layer go into one ggml graph per batch of tokens (`csrc/ggml_graph.c`, built the way llama.cpp's
`llm_graph_context` builds it), with one wait. The CPU embeds tokens, reads refinement planes from
the SSD and queues their upload.

- Every expert sits on the GPU at 4 bits (Q4_1), first from its 2-bit base plane, and is replaced in
  place by its refined version once Tidal has read the plane (within the same per-token budget).
  A token never waits for a read. Once refined, an expert stays refined, so SSD reads fall to zero
  as the model warms up.
- The cost is GPU memory: dense weights, all experts at 4 bits and the KV cache (OLMoE: 4.2 GB with
  a 1024-position cache, about the size of llama.cpp's Q4_K_M). On a shared-memory iGPU this is
  system RAM, so this mode gives up Tidal's RAM saving for speed. Models that do not fit keep the
  per-layer paths.
- KV lives on the GPU in f16 (`--kv` applies to the CPU paths). `--gpu-sessions` caches are held at
  once (default 1); a session whose cache was given to another is replayed from its tokens. Prefix
  sharing and KV spill to disk work on the CPU cache only and are off in this mode.
- Lookahead (next-layer prediction) does not apply: routing is read back once per token, and the
  refinements it asks for are used from the next token on.

Checked on lavapipe: GPU vs CPU on tiny OLMoE, Mixtral and Qwen3-MoE models (prefill, decode and a
replayed session), and OLMoE perplexity (RESULTS.md). Its speed on the Radeon 820M is unmeasured;
the PC kit's `gpu` step runs it (`g7`, `g8`).

## NPU prompt reading (built, checked on an emulated NPU only)

    cargo build --release -p tidal-cli --features npu        # Windows, for the real NPU
    tidal npu                                                # short check, needs no model
    tidal npu --pack olmoe.tidal                             # and prompts with and without it
    tidal run --pack olmoe.tidal --npu on --prompt "..."     # off by default

For AMD chips with an XDNA 2 NPU (Ryzen AI 300 and Max). The NPU only takes part in prompts:

- In each layer, the experts that most of the prompt's tokens chose run on the NPU while the CPU
  runs the others. The NPU's program always works on 512 rows, so an expert with 300 tokens costs
  it as much as one with 3; Tidal measures both sides' speed and moves the cut so that they finish
  together. Giving the busiest experts to the faster device follows KTransformers and Fiddler.
- The NPU program is FastFlowLM's `dequant_mm_Q4_1_bfp16` (MIT, vendor/fastflowlm). It multiplies by
  4-bit weights as stored, so no 16-bit copy of the model is needed. Tidal's two planes convert to
  its format with only the scale and minimum of each 64 weights rounded from 11 to 8 bits.
- That is a second copy of the experts in RAM (OLMoE: 4.1 GB, `--npu-gb`). With less room each
  layer keeps the experts it met first there, and the CPU runs the rest.
- AMD's runtime comes with the NPU driver and is loaded on first use, so the same tidal.exe runs
  on PCs without an NPU. If the NPU fails or does not answer within 2 seconds, Tidal prints a
  warning and the CPU does everything.

`--npu emulate` does the NPU's arithmetic on the CPU, with its rounding: 8 values share one exponent
and keep 8 bits. OLMoE-1B-7B-0125-Instruct read 2,048 tokens of docs/DESIGN.md with 94% of the
expert work emulated: perplexity 36.28, against 36.34 on the CPU's own int8 kernels; the most likely
next token was the same for 94% of positions.

Not known yet: speed. FastFlowLM measured 15 trillion operations a second for this program on a
Ryzen AI Max+ 395, which has faster memory than the target laptop. Its layouts and instructions
here were written from its source and not compared with its own output. `tidal npu` compares
results on the real NPU first and stops if they are wrong.

Two checks shaped this. Guessing tokens on the NPU for the CPU to check was measured first and left
out: on OLMoE it could add at most about 15%, because checking several tokens at once reads several
times more experts. And a prompt is read before writing starts, so this shortens the wait for the
first word, not the time per word.

## Plan

1. Measure first (in the PC kit): llama.cpp CPU vs llama.cpp Vulkan on the 820M for the same
   OLMoE model. If the iGPU does not beat the CPU on prompts, the GPU path is not worth building
   for this laptop. On larger iGPUs (880M/890M) and discrete GPUs it will be.
2. (Partly done: experts run on the GPU, above.) GPU prefill through ggml: Tidal already calls ggml's CPU kernels for dense weights
   (`crates/tidal-core/src/ggml.rs`). The next step is to hand prefill matmuls to a ggml backend
   (Vulkan, CUDA) and keep decode on the CPU, with the CPU path as the fallback when no device
   is found.
3. (Partly done: experts, above.) NPU prefill: measure it on the laptop, then attention, and
   prompts of one agent on the NPU while the CPU writes for another.
4. Data-center GPUs: the same split, with the base planes in VRAM and refinement planes streamed
   from host RAM or NVMe. This is where Tidal's byte savings should matter most.

Steps 2–4 are not done beyond the GPU experts above. They will be labelled untested until run on real hardware.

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
