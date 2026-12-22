# PJRT C API header

`pjrt_c_api.h` from OpenXLA (github.com/openxla/xla, `xla/pjrt/c/pjrt_c_api.h`, main branch,
fetched 2026-12-21), Apache-2.0, unchanged. PJRT is the plugin interface that Google TPUs
(`libtpu.so`), AWS Trainium/Inferentia (the Neuron PJRT plugin) and other accelerators implement.
Tidal loads a plugin at run time with `dlopen`; nothing is linked at build time.
