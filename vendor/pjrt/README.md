# PJRT C API header

`pjrt_c_api.h` from OpenXLA (github.com/openxla/xla, `xla/pjrt/c/pjrt_c_api.h`, main branch,
fetched 2026-12-21), Apache-2.0, unchanged. PJRT is the plugin interface that Google TPUs
(`libtpu.so`), AWS Trainium/Inferentia (the Neuron PJRT plugin) and other accelerators implement.
Tidal loads a plugin at run time with `dlopen`; nothing is linked at build time.

The Apache-2.0 license text is in [LICENSE](LICENSE). The header carries its own copyright and
license notice (Copyright 2022 The OpenXLA Authors).

The exact upstream commit was not recorded. To find it, match this git blob id of the file:
`pjrt_c_api.h` 2f87289572eaccf1b474715654f28b55fa8bf837 (`git hash-object pjrt_c_api.h`).
