// SPDX-License-Identifier: AGPL-3.0-only
// Thin C layer over the vendored llama.cpp/ggml quantization kernels (vendor/ggml, MIT).
// It supplies the few symbols those files expect from ggml.c / ggml-cpu.c (lookup tables,
// abort, type sizes) and exposes a small, stable API to Rust.
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float ggml_table_f32_f16[1 << 16];
float ggml_table_f32_e8m0_half[1 << 8];
float ggml_table_f32_ue4m3[1 << 8];
float ggml_table_f32_f8_e4m3[1 << 8];

#ifndef TIDAL_FULL_GGML
// With a GPU backend the whole ggml core (ggml.c) is linked and supplies these.
void ggml_abort(const char *file, int line, const char *fmt, ...) {
    fprintf(stderr, "ggml abort at %s:%d: ", file, line);
    va_list a;
    va_start(a, fmt);
    vfprintf(stderr, fmt, a);
    va_end(a);
    fputc('\n', stderr);
    abort();
}

size_t ggml_type_size(enum ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
    case GGML_TYPE_Q4_K: return sizeof(block_q4_K);
    case GGML_TYPE_Q6_K: return sizeof(block_q6_K);
    case GGML_TYPE_Q8_K: return sizeof(block_q8_K);
    default: ggml_abort(__FILE__, __LINE__, "type %d not built into tidal", (int)t); return 0;
    }
}

static int64_t blck(enum ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q8_0: return QK8_0;
    default: return QK_K;
    }
}

size_t ggml_row_size(enum ggml_type t, int64_t ne) { return ggml_type_size(t) * (size_t)(ne / blck(t)); }

const char *ggml_type_name(enum ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q8_0: return "q8_0";
    case GGML_TYPE_Q4_K: return "q4_K";
    case GGML_TYPE_Q6_K: return "q6_K";
    case GGML_TYPE_Q8_K: return "q8_K";
    default: return "?";
    }
}

#endif

void tidal_ggml_init(void) {
    for (int i = 0; i < (1 << 16); ++i) {
        ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32((ggml_fp16_t)i);
    }
    for (int i = 0; i < (1 << 8); ++i) {
        ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
        ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
        ggml_table_f32_f8_e4m3[i] = ggml_f8_e4m3_to_fp32(i);
    }
}

// type ids passed from Rust: 0 = Q8_0, 1 = Q4_K, 2 = Q6_K
static enum ggml_type ty(int t) {
    return t == 0 ? GGML_TYPE_Q8_0 : t == 1 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
}

size_t tidal_ggml_row_size(int t, int64_t n) { return ggml_row_size(ty(t), n); }
size_t tidal_ggml_act_row_size(int t, int64_t n) {
    return ggml_row_size(t == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K, n);
}

void tidal_ggml_quantize(int t, const float *src, void *dst, int64_t rows, int64_t cols) {
    switch (t) {
    case 0: quantize_q8_0(src, dst, rows, cols, NULL); break;
    case 1: quantize_q4_K(src, dst, rows, cols, NULL); break;
    default: quantize_q6_K(src, dst, rows, cols, NULL); break;
    }
}

void tidal_ggml_dequant_row(int t, const void *src, float *dst, int64_t n) {
    switch (t) {
    case 0: dequantize_row_q8_0(src, dst, n); break;
    case 1: dequantize_row_q4_K(src, dst, n); break;
    default: dequantize_row_q6_K(src, dst, n); break;
    }
}

// simd = 1: AVX2 kernels from arch/x86/quants.c; simd = 0: portable generic kernels.
void tidal_ggml_quantize_act(int t, int simd, const float *x, void *dst, int64_t n) {
    if (t == 0) {
        if (simd) quantize_row_q8_0(x, dst, n); else quantize_row_q8_0_generic(x, dst, n);
    } else {
        if (simd) quantize_row_q8_K(x, dst, n); else quantize_row_q8_K_generic(x, dst, n);
    }
}

float tidal_ggml_dot(int t, int simd, int n, const void *w, const void *xq) {
    float s = 0.0f;
    switch (t) {
    case 0:
        if (simd) ggml_vec_dot_q8_0_q8_0(n, &s, 0, w, 0, xq, 0, 1);
        else ggml_vec_dot_q8_0_q8_0_generic(n, &s, 0, w, 0, xq, 0, 1);
        break;
    case 1:
        if (simd) ggml_vec_dot_q4_K_q8_K(n, &s, 0, w, 0, xq, 0, 1);
        else ggml_vec_dot_q4_K_q8_K_generic(n, &s, 0, w, 0, xq, 0, 1);
        break;
    default:
        if (simd) ggml_vec_dot_q6_K_q8_K(n, &s, 0, w, 0, xq, 0, 1);
        else ggml_vec_dot_q6_K_q8_K_generic(n, &s, 0, w, 0, xq, 0, 1);
        break;
    }
    return s;
}
