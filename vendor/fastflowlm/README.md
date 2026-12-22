# FastFlowLM's NPU matrix program

`dequant_mm_bfp.xclbin` from github.com/ROCm/FastFlowLM (commit a2117be,
`src/xclbins/Gemma4-E4B-IT-NPU2/`), MIT, unchanged. SHA-256
`9e48483f5bac0dbe08f9368477ca56a638af37635de12d7f4052490e0cd0aad6`.

It is the compiled form of `flm-dev-kit/FLM_Xclbin/dequant_mm_Q4_1_bfp16` in the same repository:
8 columns of an XDNA 2 NPU multiply inputs by 4-bit weights. Its README there gives the data
layouts, which `crates/tidal-core/src/npu` follows. Rebuilding it needs Linux, AMD's mlir-aie and
the Peano compiler; a rebuild can move the parameter addresses in `npu/txn.rs`.
