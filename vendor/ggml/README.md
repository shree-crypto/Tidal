# Code vendored from ggml (llama.cpp)

Source: https://github.com/ggml-org/llama.cpp, commit 927f2a29 (the `ggml/` directory).
License: MIT (copy in [LICENSE](LICENSE)). Copyright (c) 2023-2026 The ggml authors.

Files, each copied unchanged from the same path under `ggml/` upstream:

| Directory | Files | What Tidal uses them for |
|---|---|---|
| `include/` | `ggml.h`, `ggml-alloc.h`, `ggml-backend.h`, `ggml-cpu.h`, `gguf.h` | Type and block definitions the kernels need. |
| `src/` | `ggml-common.h`, `ggml-impl.h`, `ggml-quants.c`, `ggml-quants.h` | Q8_0, Q4_K and Q6_K block formats, quantize and dequantize. |
| `src/ggml-cpu/` | `quants.c`, `quants.h`, `ggml-cpu-impl.h`, `simd-mappings.h`, `vec.h`, `arch-fallback.h` | Portable dot-product kernels. |
| `src/ggml-cpu/arch/x86/` | `quants.c` | AVX2 dot-product kernels. |
| `CMakeLists.txt`, `cmake/` | all | ggml's CMake build. |
| `include/`, `src/` | the rest of ggml's top-level headers and sources | ggml core (graphs, backends, allocator), built only with the `vulkan` or `cuda` feature. |
| `src/ggml-vulkan/` | whole directory | llama.cpp's Vulkan backend (`vulkan` feature). |
| `src/ggml-cuda/` | whole directory | llama.cpp's CUDA backend (`cuda` feature). |

Tidal compiles the CPU files with the `cc` crate (`crates/tidal-core/build.rs`) and calls them
through `crates/tidal-core/csrc/ggml_shim.c` and `crates/tidal-core/src/ggml.rs`. Without a GPU
feature the shim, not this directory, supplies the few symbols the files expect from `ggml.c` and
`ggml-cpu.c`.

With the `vulkan` or `cuda` feature, `build.rs` builds the ggml core and the backend with CMake
(`crates/tidal-core/csrc/ggml-gpu/CMakeLists.txt`, CPU backend off) and Tidal calls it through
`crates/tidal-core/csrc/ggml_gpu.c` and `crates/tidal-core/src/ggml_gpu.rs`. The other ggml
backends (Metal, SYCL, CANN, OpenCL and so on) are not vendored.

Changes made here (list every change to a vendored file):

- `src/ggml-vulkan/ggml-vulkan.cpp`: `ggml_vk_use_mul_mat_vec_id` reads its token limit (upstream:
  8) from `GGML_VK_MUL_MAT_VEC_ID_MAX` when set, so the PC kit can measure where the matrix-matrix
  expert kernel overtakes the matrix-vector one on a given GPU. Unset, behaviour is upstream's.
