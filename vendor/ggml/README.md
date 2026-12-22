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

Tidal compiles these with the `cc` crate (`crates/tidal-core/build.rs`) and calls them through
`crates/tidal-core/csrc/ggml_shim.c` and `crates/tidal-core/src/ggml.rs`. The shim, not this
directory, supplies the few symbols the files expect from `ggml.c` and `ggml-cpu.c`.

Changes made here: none. If a file must change to fix a build or a bug, list the change in this
file.
