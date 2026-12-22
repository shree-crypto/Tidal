// SPDX-License-Identifier: AGPL-3.0-only
// Non-x86 builds: route the SIMD entry points to ggml's generic kernels.
#include "ggml-cpu/quants.h"
void quantize_row_q8_0(const float *x, void *y, int64_t k) { quantize_row_q8_0_generic(x, y, k); }
void quantize_row_q8_K(const float *x, void *y, int64_t k) { quantize_row_q8_K_generic(x, y, k); }
void ggml_vec_dot_q8_0_q8_0(int n, float *s, size_t bs, const void *x, size_t bx, const void *y, size_t by, int nrc) { ggml_vec_dot_q8_0_q8_0_generic(n, s, bs, x, bx, y, by, nrc); }
void ggml_vec_dot_q4_K_q8_K(int n, float *s, size_t bs, const void *x, size_t bx, const void *y, size_t by, int nrc) { ggml_vec_dot_q4_K_q8_K_generic(n, s, bs, x, bx, y, by, nrc); }
void ggml_vec_dot_q6_K_q8_K(int n, float *s, size_t bs, const void *x, size_t bx, const void *y, size_t by, int nrc) { ggml_vec_dot_q6_K_q8_K_generic(n, s, bs, x, bx, y, by, nrc); }
