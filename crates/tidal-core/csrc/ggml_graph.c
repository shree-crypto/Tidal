// SPDX-License-Identifier: AGPL-3.0-only
// The whole forward pass of a Tidal MoE model as one ggml graph on a GPU backend (Vulkan or CUDA),
// built the way llama.cpp builds it (llm_graph_context: build_norm, build_attn with flash
// attention, build_moe_ffn): one submission and one wait per batch of tokens. The CPU only embeds
// tokens, reads refinement planes from the SSD and queues their upload into the expert banks.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TT_KINDS = 12 };
// per-layer weight kinds; the "layer" index n_layer holds the globals
enum { K_ATTN_NORM, K_WQ, K_WK, K_WV, K_WO, K_QNORM, K_KNORM, K_FFN_NORM, K_ROUTER, K_GATE, K_UP, K_DOWN };
enum { G_OUT_NORM, G_LM_HEAD };

typedef struct tt_cfg {
    int64_t vocab, hidden, layers, heads, kv_heads, head_dim, experts, top_k, inter;
    int64_t ctx, sessions;  // KV positions per session, sessions held at once
    float rope_theta, eps;
    int32_t qk_norm;        // 0 none, 1 whole row, 2 per head
    int32_t routing;        // 0 softmax then top-k, 1 top-k then softmax
    int32_t renorm;         // softmax-then-top-k: renormalise the chosen weights
    int32_t flash_attn;     // 1: ggml_flash_attn_ext; 0: q.k, softmax, v as separate ops
} tt_cfg;

typedef struct tt_ctx {
    tt_cfg cfg;
    ggml_backend_t backend;
    struct ggml_context * wctx;      // weights, banks and KV cache
    ggml_backend_buffer_t wbuf;
    struct ggml_tensor ** w;         // [(layers + 1) * TT_KINDS]
    struct ggml_tensor ** kc, ** vc; // per layer [kv_dim, ctx * sessions] F16
    ggml_gallocr_t alloc;
    ggml_backend_buffer_t pin;       // pinned host staging for inputs and outputs (may be NULL)
    int checked;                     // graph ops checked against the backend
    char name[256];
} tt_ctx;

static void tt_err(char * err, size_t n, const char * m) { if (err && n) snprintf(err, n, "%s", m); }

tt_ctx * tt_open(const tt_cfg * cfg, char * err, size_t errlen) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!dev) { tt_err(err, errlen, "no GPU found by ggml"); return NULL; }
    tt_ctx * c = calloc(1, sizeof *c);
    c->cfg = *cfg;
    c->backend = ggml_backend_dev_init(dev, NULL);
    if (!c->backend) { tt_err(err, errlen, "could not open the GPU"); free(c); return NULL; }
    snprintf(c->name, sizeof c->name, "%s: %s", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    size_t nt = (size_t)(cfg->layers + 1) * TT_KINDS + 2 * cfg->layers;
    struct ggml_init_params p = { nt * ggml_tensor_overhead(), NULL, true };
    c->wctx = ggml_init(p);
    c->w = calloc((size_t)(cfg->layers + 1) * TT_KINDS, sizeof *c->w);
    c->kc = calloc((size_t)cfg->layers, sizeof *c->kc);
    c->vc = calloc((size_t)cfg->layers, sizeof *c->vc);
    return c;
}

const char * tt_name(const tt_ctx * c) { return c->name; }

// free device memory in bytes (0 if the backend does not say)
size_t tt_free_mem(const tt_ctx * c) {
    size_t fr = 0, tot = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(c->backend), &fr, &tot);
    return fr;
}

// declare a weight: `type` is a ggml type id, ne0 the row length; before tt_alloc
int tt_def(tt_ctx * c, int32_t layer, int32_t kind, int32_t type, int64_t ne0, int64_t ne1, int64_t ne2) {
    if (layer < 0 || layer > c->cfg.layers || kind < 0 || kind >= TT_KINDS || c->wbuf) return -1;
    struct ggml_tensor * t = ne2 > 1 ? ggml_new_tensor_3d(c->wctx, (enum ggml_type)type, ne0, ne1, ne2)
                           : ne1 > 1 ? ggml_new_tensor_2d(c->wctx, (enum ggml_type)type, ne0, ne1)
                                     : ggml_new_tensor_1d(c->wctx, (enum ggml_type)type, ne0);
    c->w[layer * TT_KINDS + kind] = t;
    return 0;
}

// allocate every declared weight and the KV cache on the GPU in one buffer
int tt_alloc(tt_ctx * c, char * err, size_t errlen) {
    int64_t kvd = c->cfg.kv_heads * c->cfg.head_dim;
    for (int64_t l = 0; l < c->cfg.layers; l++) {
        c->kc[l] = ggml_new_tensor_2d(c->wctx, GGML_TYPE_F16, kvd, c->cfg.ctx * c->cfg.sessions);
        c->vc[l] = ggml_new_tensor_2d(c->wctx, GGML_TYPE_F16, kvd, c->cfg.ctx * c->cfg.sessions);
    }
    c->wbuf = ggml_backend_alloc_ctx_tensors(c->wctx, c->backend);
    if (!c->wbuf) { tt_err(err, errlen, "GPU memory is too small for the model"); return -1; }
    ggml_backend_buffer_clear(c->wbuf, 0);
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    return 0;
}

size_t tt_bytes(const tt_ctx * c) { return c->wbuf ? ggml_backend_buffer_get_size(c->wbuf) : 0; }

// copy bytes into a weight at `offset` and wait (loading)
int tt_set(tt_ctx * c, int32_t layer, int32_t kind, const void * data, size_t offset, size_t n) {
    struct ggml_tensor * t = c->w[layer * TT_KINDS + kind];
    if (!t || offset + n > ggml_nbytes(t)) return -1;
    ggml_backend_tensor_set(t, data, offset, n);
    return 0;
}

static struct ggml_tensor * W(tt_ctx * c, int64_t l, int k) { return c->w[l * TT_KINDS + k]; }

// Run n tokens of one session.
//   x: [n, hidden] embeddings; rows: [n] KV rows (session slot * ctx + position);
//   mask: [n, n_kv] F16 (0 or -inf), n_kv: positions attended (from kv_off);
//   kv_off: first KV row of the session; logits_rows: 0 none, 1 last token, n every token;
//   logits: [logits_rows, vocab]; sel/wts: [layers, n, top_k] chosen experts and weights, or both
//   NULL when the caller needs no routing (then nothing extra is copied or read back).
int tt_eval(tt_ctx * c, int32_t n, const float * x, const int32_t * rows, const uint16_t * mask,
            int32_t n_kv, int64_t kv_off, int32_t logits_rows, float * logits, int32_t * sel,
            float * wts, char * err, size_t errlen) {
    struct timespec T0, T1, T2, T3; clock_gettime(CLOCK_MONOTONIC, &T0);
    const tt_cfg * f = &c->cfg;
    const int64_t H = f->hidden, hd = f->head_dim, nh = f->heads, nkh = f->kv_heads, E = f->experts,
                  K = f->top_k, kvd = nkh * hd, qd = nh * hd;
    size_t meta = ggml_tensor_overhead() * (size_t)(64 * f->layers + 64) + ggml_graph_overhead_custom(8192, false);
    struct ggml_init_params p = { meta, NULL, true };
    struct ggml_context * g = ggml_init(p);
    struct ggml_cgraph * gf = ggml_new_graph_custom(g, 8192, false);

    struct ggml_tensor * tx = ggml_new_tensor_2d(g, GGML_TYPE_F32, H, n);
    struct ggml_tensor * trow = ggml_new_tensor_1d(g, GGML_TYPE_I32, n);
    struct ggml_tensor * tpos = ggml_new_tensor_1d(g, GGML_TYPE_I32, n);
    struct ggml_tensor * tmask = ggml_new_tensor_2d(g, GGML_TYPE_F16, n_kv, n);
    ggml_set_input(tx); ggml_set_input(trow); ggml_set_input(tpos); ggml_set_input(tmask);
    struct ggml_tensor ** osel = calloc((size_t)f->layers, sizeof *osel);
    struct ggml_tensor ** ow = calloc((size_t)f->layers, sizeof *ow);

    struct ggml_tensor * hs = tx;
    const float kq_scale = 1.0f / sqrtf((float)hd);
    for (int64_t l = 0; l < f->layers; l++) {
        struct ggml_tensor * cur = ggml_mul(g, ggml_rms_norm(g, hs, f->eps), W(c, l, K_ATTN_NORM));
        struct ggml_tensor * q = ggml_mul_mat(g, W(c, l, K_WQ), cur); // [qd, n]
        struct ggml_tensor * k = ggml_mul_mat(g, W(c, l, K_WK), cur); // [kvd, n]
        struct ggml_tensor * v = ggml_mul_mat(g, W(c, l, K_WV), cur);
        if (f->qk_norm == 1) {
            q = ggml_mul(g, ggml_rms_norm(g, q, f->eps), W(c, l, K_QNORM));
            k = ggml_mul(g, ggml_rms_norm(g, k, f->eps), W(c, l, K_KNORM));
        }
        q = ggml_reshape_3d(g, q, hd, nh, n);
        k = ggml_reshape_3d(g, k, hd, nkh, n);
        if (f->qk_norm == 2) {
            q = ggml_mul(g, ggml_rms_norm(g, q, f->eps), W(c, l, K_QNORM));
            k = ggml_mul(g, ggml_rms_norm(g, k, f->eps), W(c, l, K_KNORM));
        }
        // "rotate half" pairs (i, i + hd/2) = ggml's NEOX mode
        q = ggml_rope_ext(g, q, tpos, NULL, (int)hd, GGML_ROPE_TYPE_NEOX, 0, f->rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(g, k, tpos, NULL, (int)hd, GGML_ROPE_TYPE_NEOX, 0, f->rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        // attention reads views of the set_rows results, not of the caches, so the graph itself
        // says the writes come first (a backend may reorder nodes that look independent)
        struct ggml_tensor * ks = ggml_set_rows(g, c->kc[l], ggml_reshape_2d(g, k, kvd, n), trow);
        struct ggml_tensor * vs = ggml_set_rows(g, c->vc[l], v, trow);
        size_t es = ggml_element_size(c->kc[l]);
        struct ggml_tensor * kk = ggml_view_3d(g, ks, hd, nkh, n_kv, hd * es, kvd * es, kv_off * kvd * es);
        struct ggml_tensor * vv = ggml_view_3d(g, vs, hd, nkh, n_kv, hd * es, kvd * es, kv_off * kvd * es);
        struct ggml_tensor * qp = ggml_permute(g, q, 0, 2, 1, 3);  // [hd, n, nh]
        kk = ggml_permute(g, kk, 0, 2, 1, 3);                      // [hd, n_kv, nkh]
        vv = ggml_permute(g, vv, 0, 2, 1, 3);
        struct ggml_tensor * att;
        if (f->flash_attn) {
            att = ggml_flash_attn_ext(g, qp, kk, vv, tmask, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            att = ggml_reshape_2d(g, att, qd, n);                  // result is [hd, nh, n]
        } else {
            // llama.cpp's path without flash attention
            struct ggml_tensor * kq = ggml_mul_mat(g, kk, qp);    // [n_kv, n, nh]
            kq = ggml_soft_max_ext(g, kq, tmask, kq_scale, 0.0f);
            struct ggml_tensor * vt = ggml_cont(g, ggml_permute(g, vv, 1, 0, 2, 3)); // [n_kv, hd, nkh]
            struct ggml_tensor * kqv = ggml_mul_mat(g, vt, kq);   // [hd, n, nh]
            att = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, kqv, 0, 2, 1, 3)), qd, n);
        }
        hs = ggml_add(g, hs, ggml_mul_mat(g, W(c, l, K_WO), att));

        cur = ggml_mul(g, ggml_rms_norm(g, hs, f->eps), W(c, l, K_FFN_NORM));
        struct ggml_tensor * lg = ggml_mul_mat(g, W(c, l, K_ROUTER), cur); // [E, n]
        struct ggml_tensor * s, * wsel;
        if (f->routing == 0) {
            struct ggml_tensor * pr = ggml_soft_max(g, lg);
            s = ggml_argsort_top_k(g, pr, (int)K);                     // [K, n], descending
            wsel = ggml_get_rows(g, ggml_reshape_3d(g, pr, 1, E, n), s); // [1, K, n]
            if (f->renorm) {
                struct ggml_tensor * w2 = ggml_reshape_2d(g, wsel, K, n);
                w2 = ggml_div(g, w2, ggml_sum_rows(g, w2));
                wsel = ggml_reshape_3d(g, w2, 1, K, n);
            }
        } else {
            s = ggml_argsort_top_k(g, lg, (int)K);
            struct ggml_tensor * w2 = ggml_reshape_2d(g, ggml_get_rows(g, ggml_reshape_3d(g, lg, 1, E, n), s), K, n);
            wsel = ggml_reshape_3d(g, ggml_soft_max(g, w2), 1, K, n);
        }
        // the routing goes into the graph now, before the experts, so its nodes stay in the order
        // llama.cpp's graph has (softmax, reshape, argsort, view, get_rows) and the Vulkan backend
        // runs them as one fused top-k step (llama-graph.cpp does the same)
        ggml_build_forward_expand(gf, wsel);
        struct ggml_tensor * c3 = ggml_reshape_3d(g, cur, H, 1, n);
        struct ggml_tensor * gt = ggml_mul_mat_id(g, W(c, l, K_GATE), c3, s); // [inter, K, n]
        struct ggml_tensor * ut = ggml_mul_mat_id(g, W(c, l, K_UP), c3, s);
        struct ggml_tensor * y = ggml_mul_mat_id(g, W(c, l, K_DOWN), ggml_swiglu_split(g, gt, ut), s); // [H, K, n]
        y = ggml_mul(g, y, wsel);
        struct ggml_tensor * moe = ggml_view_2d(g, y, H, n, y->nb[2], 0);
        for (int64_t j = 1; j < K; j++)
            moe = ggml_add(g, moe, ggml_view_2d(g, y, H, n, y->nb[2], j * y->nb[1]));
        if (K == 1) moe = ggml_cont(g, moe);
        hs = ggml_add(g, hs, moe);
        if (sel) {
            // ids are a view of the argsort, which the allocator would reuse, so they are copied;
            // the weights are read in place when they are a tensor of their own
            osel[l] = ggml_cont(g, s);
            ow[l] = wsel->view_src ? ggml_cont(g, wsel) : wsel;
            ggml_set_output(osel[l]); ggml_set_output(ow[l]);
            ggml_build_forward_expand(gf, osel[l]); ggml_build_forward_expand(gf, ow[l]);
        }
    }
    struct ggml_tensor * out = NULL;
    if (logits_rows > 0) {
        struct ggml_tensor * fin = hs;
        if (logits_rows == 1 && n > 1) fin = ggml_view_2d(g, hs, H, 1, hs->nb[1], (size_t)(n - 1) * hs->nb[1]);
        fin = ggml_mul(g, ggml_rms_norm(g, fin, f->eps), W(c, f->layers, G_OUT_NORM));
        out = ggml_mul_mat(g, W(c, f->layers, G_LM_HEAD), fin); // [vocab, rows]
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
    } else {
        ggml_build_forward_expand(gf, hs);
    }

    int rc = 0;
    if (!c->checked) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            struct ggml_tensor * t = ggml_graph_node(gf, i);
            if (!ggml_backend_supports_op(c->backend, t)) {
                if (err && errlen) snprintf(err, errlen, "the GPU backend cannot run %s (%s)", ggml_op_desc(t), t->name);
                rc = -4; goto done;
            }
        }
        c->checked = 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &T1);
    if (!ggml_gallocr_alloc_graph(c->alloc, gf)) { tt_err(err, errlen, "GPU memory for activations is too small"); rc = -2; goto done; }
    {
        // Copies from ordinary memory make ggml's Vulkan backend wait on each one (it stages
        // them through one shared buffer), so inputs and outputs go through pinned host memory:
        // then the copies, the graph and the read-backs queue up and the batch waits once.
        size_t o_x = 0, o_row = o_x + ggml_nbytes(tx), o_pos = o_row + ggml_nbytes(trow),
               o_mask = o_pos + ggml_nbytes(tpos), o_sel = GGML_PAD(o_mask + ggml_nbytes(tmask), 64),
               o_w = o_sel + (sel ? (size_t)f->layers * n * K * sizeof(int32_t) : 0),
               o_lg = o_w + (sel ? (size_t)f->layers * n * K * sizeof(float) : 0),
               total = o_lg + (out ? ggml_nbytes(out) : 0);
        if (!c->pin || ggml_backend_buffer_get_size(c->pin) < total) {
            if (c->pin) ggml_backend_buffer_free(c->pin);
            ggml_backend_buffer_type_t ht = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(c->backend));
            c->pin = ht ? ggml_backend_buft_alloc_buffer(ht, total + total / 2) : NULL;
        }
        uint8_t * heap = NULL;
        uint8_t * b = c->pin ? (uint8_t *)ggml_backend_buffer_get_base(c->pin) : (heap = malloc(total));
        memcpy(b + o_x, x, ggml_nbytes(tx));
        memcpy(b + o_row, rows, ggml_nbytes(trow));
        int32_t * pos = (int32_t *)(b + o_pos);
        for (int i = 0; i < n; i++) pos[i] = (int32_t)(rows[i] - kv_off);
        memcpy(b + o_mask, mask, ggml_nbytes(tmask));
        ggml_backend_tensor_set_async(c->backend, tx, b + o_x, 0, ggml_nbytes(tx));
        ggml_backend_tensor_set_async(c->backend, trow, b + o_row, 0, ggml_nbytes(trow));
        ggml_backend_tensor_set_async(c->backend, tpos, b + o_pos, 0, ggml_nbytes(tpos));
        ggml_backend_tensor_set_async(c->backend, tmask, b + o_mask, 0, ggml_nbytes(tmask));
        clock_gettime(CLOCK_MONOTONIC, &T2);
        if (ggml_backend_graph_compute_async(c->backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_synchronize(c->backend);
            free(heap); tt_err(err, errlen, "GPU compute failed"); rc = -3; goto done;
        }
        for (int64_t l = 0; sel && l < f->layers; l++) {
            ggml_backend_tensor_get_async(c->backend, osel[l], b + o_sel + (size_t)l * n * K * sizeof(int32_t), 0, ggml_nbytes(osel[l]));
            ggml_backend_tensor_get_async(c->backend, ow[l], b + o_w + (size_t)l * n * K * sizeof(float), 0, ggml_nbytes(ow[l]));
        }
        if (out) ggml_backend_tensor_get_async(c->backend, out, b + o_lg, 0, ggml_nbytes(out));
        clock_gettime(CLOCK_MONOTONIC, &T3);
        ggml_backend_synchronize(c->backend); // the one wait
        { struct timespec T4; clock_gettime(CLOCK_MONOTONIC, &T4);
          #define MS(a,b) ((b.tv_sec-a.tv_sec)*1e3+(b.tv_nsec-a.tv_nsec)/1e6)
          if (getenv("TT_PROF")) fprintf(stderr, "TTPROF n=%d build %.3f alloc+copy %.3f submit %.3f wait %.3f ms\n", n, MS(T0,T1), MS(T1,T2), MS(T2,T3), MS(T3,T4)); }
        if (sel) memcpy(sel, b + o_sel, o_w - o_sel);
        if (wts) memcpy(wts, b + o_w, o_lg - o_w);
        if (out) memcpy(logits, b + o_lg, ggml_nbytes(out));
        free(heap);
    }
done:
    free(osel); free(ow);
    ggml_free(g);
    return rc;
}

void tt_close(tt_ctx * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->pin) ggml_backend_buffer_free(c->pin);
    if (c->wbuf) ggml_backend_buffer_free(c->wbuf);
    ggml_free(c->wctx);
    ggml_backend_free(c->backend);
    free(c->w); free(c->kc); free(c->vc);
    free(c);
}
