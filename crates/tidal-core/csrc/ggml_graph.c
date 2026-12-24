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
    int64_t slots;          // expert slots per layer bank; 0 or >= experts: every expert, no lookup
} tt_cfg;

typedef struct tt_ctx {
    tt_cfg cfg;
    ggml_backend_t backend;
    struct ggml_context * wctx;      // weights, banks and KV cache
    ggml_backend_buffer_t wbuf;
    struct ggml_tensor ** w;         // [(layers + 1) * TT_KINDS]
    struct ggml_tensor ** kc, ** vc; // per layer [kv_dim, ctx * sessions] F16
    struct ggml_tensor ** map;       // per layer [1, experts] I32: expert -> bank slot (NULL: none)
    ggml_gallocr_t alloc;
    ggml_backend_buffer_t pin;       // pinned host staging for inputs and outputs (may be NULL)
    int checked;                     // graph ops checked against the backend
    // Graph metadata lives in buffers kept between batches, one per kind of batch, so a batch
    // of the same kind builds its tensors at the same addresses as last time. ggml's CUDA and
    // Vulkan backends replay the work they recorded for a graph (CUDA graphs, captured command
    // buffers) only when its nodes compare equal byte for byte, addresses included.
    void * meta[6];
    uint64_t meta_key[6], meta_use[6], meta_clock;
    // The graph of the last batch, kept: a next batch of the same shape (decode, token after
    // token) runs it again as it is, without building or placing it again (llama.cpp reuses its
    // graph the same way). Only the batch right after it may, so the activations are where the
    // allocator put them for this graph.
    struct {
        int64_t key[8];
        struct ggml_context * g;
        struct ggml_cgraph * gf;
        struct ggml_tensor * tx, * trow, * tpos, * tmask, * tem, * out, * omid, * oend;
        struct ggml_tensor ** osel, ** ow, ** ohs;
    } last;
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
    size_t nt = (size_t)(cfg->layers + 1) * TT_KINDS + 3 * cfg->layers;
    struct ggml_init_params p = { nt * ggml_tensor_overhead(), NULL, true };
    c->wctx = ggml_init(p);
    c->w = calloc((size_t)(cfg->layers + 1) * TT_KINDS, sizeof *c->w);
    c->kc = calloc((size_t)cfg->layers, sizeof *c->kc);
    c->vc = calloc((size_t)cfg->layers, sizeof *c->vc);
    return c;
}

const char * tt_name(const tt_ctx * c) { return c->name; }

// free device memory in bytes (0 if the backend does not say)
// 1 when the GPU shares the system's memory (an integrated GPU): its free memory says little
int tt_shared_mem(const tt_ctx * c) {
    return ggml_backend_dev_type(ggml_backend_get_device(c->backend)) == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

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
    if (c->cfg.slots > 0 && c->cfg.slots < c->cfg.experts) {
        c->map = calloc((size_t)c->cfg.layers, sizeof *c->map);
        for (int64_t l = 0; l < c->cfg.layers; l++)
            c->map[l] = ggml_new_tensor_2d(c->wctx, GGML_TYPE_I32, 1, c->cfg.experts);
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

// copy layer `layer`'s expert -> slot table ([experts] slot indices) to the GPU and wait
int tt_set_map(tt_ctx * c, int32_t layer, const int32_t * map) {
    if (!c->map || layer < 0 || layer >= c->cfg.layers) return -1;
    ggml_backend_tensor_set(c->map[layer], map, 0, ggml_nbytes(c->map[layer]));
    return 0;
}

static struct ggml_tensor * W(tt_ctx * c, int64_t l, int k) { return c->w[l * TT_KINDS + k]; }

// Run n tokens of one session.
//   x: [n, hidden] embeddings; rows: [n] KV rows (session slot * ctx + position);
//   mask: [n, n_kv] F16 (0 or -inf), n_kv: positions attended (from kv_off);
//   kv_off: first KV row of the session; logits_rows: 0 none, 1 last token, n every token;
//   logits: [logits_rows, vocab]; sel/wts: [layers, n, top_k] chosen experts and weights, or both
//   NULL when the caller needs no routing (then nothing extra is copied or read back).
//   l0: first layer to run; with l0 > 0, x is the hidden state entering layer l0 (taken from an
//   earlier pass's hs_out) and only layers l0.. are run, written and read back.
//   hs_out: [layers, n, hidden] the hidden state entering each layer after l0, or NULL.
//   l0 == layers runs only the output head on x.
//   stop >= 0: run layers l0..stop only, and at layer `stop` weight each expert by emask
//   ([experts], 1 or 0); stop_out gets [2, n, hidden]: the hidden state after that layer's
//   attention, and after its masked experts too. No logits then. stop < 0: as usual.
int tt_eval(tt_ctx * c, int32_t n, const float * x, const int32_t * rows, const uint16_t * mask,
            int32_t n_kv, int64_t kv_off, int32_t logits_rows, float * logits, int32_t * sel,
            float * wts, int32_t l0, float * hs_out, int32_t stop, const float * emask,
            float * stop_out, char * err, size_t errlen) {
    const tt_cfg * f = &c->cfg;
    const int64_t H = f->hidden, hd = f->head_dim, nh = f->heads, nkh = f->kv_heads, E = f->experts,
                  K = f->top_k, kvd = nkh * hd, qd = nh * hd;
    static int prof = -1, reuse_on = -1;
    if (prof < 0) prof = getenv("TIDAL_GPU_PROF") != NULL;
    if (reuse_on < 0) { const char * r = getenv("TIDAL_GPU_REUSE"); reuse_on = !(r && r[0] == '0'); }
    const int64_t t0 = prof ? ggml_time_us() : 0;
    size_t meta = ggml_tensor_overhead() * (size_t)(64 * f->layers + 64) + ggml_graph_overhead_custom(8192, false);
    // the kind of batch: same kind, same node addresses (see tt_ctx.meta)
    const uint64_t kind = (uint64_t)n | (uint64_t)(logits_rows == 0 ? 0 : logits_rows == 1 ? 1 : 2) << 32 |
                          (uint64_t)(sel != NULL) << 34 | (uint64_t)(hs_out != NULL) << 35 |
                          (uint64_t)(stop >= 0) << 36 | (uint64_t)(l0 & 0xffff) << 40;
    const int64_t key[8] = { n, n_kv, kv_off, logits_rows, sel != NULL, hs_out != NULL, stop, l0 };
    const int reuse = reuse_on && c->last.g && !memcmp(key, c->last.key, sizeof key);
    struct ggml_context * g = NULL;
    struct ggml_cgraph * gf = NULL;
    struct ggml_tensor * tx, * trow, * tpos, * tmask, * tem = NULL, * omid = NULL, * oend = NULL, * out = NULL;
    struct ggml_tensor ** osel, ** ow, ** ohs;
    const int64_t l_end = stop >= 0 ? stop + 1 : f->layers;
    int rc = 0;
    if (reuse) {
        g = c->last.g; gf = c->last.gf; tx = c->last.tx; trow = c->last.trow; tpos = c->last.tpos;
        tmask = c->last.tmask; tem = c->last.tem; out = c->last.out; omid = c->last.omid; oend = c->last.oend;
        osel = c->last.osel; ow = c->last.ow; ohs = c->last.ohs;
        c->last.g = NULL; c->last.osel = c->last.ow = c->last.ohs = NULL;
        goto run;
    }
    if (c->last.g) { ggml_free(c->last.g); c->last.g = NULL; }
    free(c->last.osel); free(c->last.ow); free(c->last.ohs);
    c->last.osel = c->last.ow = c->last.ohs = NULL;
    int mi = 0;
    for (int i = 0; i < 6; i++) {
        if (c->meta[i] && c->meta_key[i] == kind) { mi = i; break; }
        if (c->meta_use[i] < c->meta_use[mi]) mi = i;
        if (i == 5) {
            if (!c->meta[mi]) c->meta[mi] = malloc(meta);
            c->meta_key[mi] = kind;
        }
    }
    c->meta_use[mi] = ++c->meta_clock;
    if (!c->meta[mi]) { tt_err(err, errlen, "out of memory"); return -1; }
    struct ggml_init_params p = { meta, c->meta[mi], true };
    g = ggml_init(p);
    gf = ggml_new_graph_custom(g, 8192, false);

    tx = ggml_new_tensor_2d(g, GGML_TYPE_F32, H, n);
    trow = ggml_new_tensor_1d(g, GGML_TYPE_I32, n);
    tpos = ggml_new_tensor_1d(g, GGML_TYPE_I32, n);
    tmask = ggml_new_tensor_2d(g, GGML_TYPE_F16, n_kv, n);
    ggml_set_input(tx); ggml_set_input(trow); ggml_set_input(tpos); ggml_set_input(tmask);
    if (stop >= 0) { tem = ggml_new_tensor_2d(g, GGML_TYPE_F32, 1, E); ggml_set_input(tem); }
    osel = calloc((size_t)f->layers, sizeof *osel);
    ow = calloc((size_t)f->layers, sizeof *ow);
    ohs = calloc((size_t)f->layers, sizeof *ohs);
    if (l0 < 0 || l0 > f->layers || (stop >= 0 && (stop < l0 || stop >= f->layers || !emask || !stop_out))) { tt_err(err, errlen, "bad first layer"); free(osel); free(ow); free(ohs); ggml_free(g); return -1; }

    struct ggml_tensor * hs = tx;
    const float kq_scale = 1.0f / sqrtf((float)hd);
    for (int64_t l = l0; l < l_end; l++) {
        if (hs_out && l > l0) { ohs[l] = hs; ggml_set_output(hs); }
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
        if (l == stop) { omid = hs; ggml_set_output(omid); }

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
        struct ggml_tensor * wout = wsel; // the routing as chosen, before any mask
        if (l == stop) {
            // this round's experts only: the others get weight 0
            struct ggml_tensor * sm = ggml_cont(g, s);
            struct ggml_tensor * m = ggml_get_rows(g, tem, ggml_reshape_1d(g, sm, K * n));
            wsel = ggml_mul(g, wsel, ggml_reshape_3d(g, m, 1, K, n));
        }
        ggml_build_forward_expand(gf, wsel);
        struct ggml_tensor * c3 = ggml_reshape_3d(g, cur, H, 1, n);
        // with an expert cache the banks hold slots, not experts: look each expert's slot up
        // (an expert the cache lacks maps to some slot; the caller sees it in sel and reruns)
        struct ggml_tensor * ids = s, * sc = NULL;
        if (c->map) {
            sc = ggml_cont(g, s);
            ids = ggml_reshape_2d(g, ggml_get_rows(g, c->map[l], ggml_reshape_1d(g, sc, K * n)), K, n);
        }
        struct ggml_tensor * gt = ggml_mul_mat_id(g, W(c, l, K_GATE), c3, ids); // [inter, K, n]
        struct ggml_tensor * ut = ggml_mul_mat_id(g, W(c, l, K_UP), c3, ids);
        struct ggml_tensor * y = ggml_mul_mat_id(g, W(c, l, K_DOWN), ggml_swiglu_split(g, gt, ut), ids); // [H, K, n]
        y = ggml_mul(g, y, wsel);
        struct ggml_tensor * moe = ggml_view_2d(g, y, H, n, y->nb[2], 0);
        for (int64_t j = 1; j < K; j++)
            moe = ggml_add(g, moe, ggml_view_2d(g, y, H, n, y->nb[2], j * y->nb[1]));
        if (K == 1) moe = ggml_cont(g, moe);
        hs = ggml_add(g, hs, moe);
        if (l == stop) { oend = hs; ggml_set_output(oend); ggml_build_forward_expand(gf, oend); }
        if (sel) {
            // ids are a view of the argsort, which the allocator would reuse, so they are copied;
            // the weights are read in place when they are a tensor of their own
            osel[l] = sc ? sc : ggml_cont(g, s);
            ow[l] = wout->view_src ? ggml_cont(g, wout) : wout;
            ggml_set_output(osel[l]); ggml_set_output(ow[l]);
            ggml_build_forward_expand(gf, osel[l]); ggml_build_forward_expand(gf, ow[l]);
        }
    }
    if (logits_rows > 0 && stop < 0) {
        struct ggml_tensor * fin = hs;
        if (logits_rows == 1 && n > 1) fin = ggml_view_2d(g, hs, H, 1, hs->nb[1], (size_t)(n - 1) * hs->nb[1]);
        fin = ggml_mul(g, ggml_rms_norm(g, fin, f->eps), W(c, f->layers, G_OUT_NORM));
        out = ggml_mul_mat(g, W(c, f->layers, G_LM_HEAD), fin); // [vocab, rows]
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
    } else {
        ggml_build_forward_expand(gf, hs);
    }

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
run:;
    const int64_t t1 = prof ? ggml_time_us() : 0;
    if (!reuse && !ggml_gallocr_alloc_graph(c->alloc, gf)) { tt_err(err, errlen, "GPU memory for activations is too small"); rc = -2; goto done; }
    {
        // Copies from ordinary memory make ggml's Vulkan backend wait on each one (it stages
        // them through one shared buffer), so inputs and outputs go through pinned host memory:
        // then the copies, the graph and the read-backs queue up and the batch waits once.
        size_t o_x = 0, o_row = o_x + ggml_nbytes(tx), o_pos = o_row + ggml_nbytes(trow),
               o_mask = o_pos + ggml_nbytes(tpos), o_sel = GGML_PAD(o_mask + ggml_nbytes(tmask), 64),
               o_w = o_sel + (sel ? (size_t)f->layers * n * K * sizeof(int32_t) : 0),
               o_lg = o_w + (sel ? (size_t)f->layers * n * K * sizeof(float) : 0),
               o_hs = GGML_PAD(o_lg + (out ? ggml_nbytes(out) : 0), 64),
               o_st = o_hs + (hs_out ? (size_t)f->layers * n * H * sizeof(float) : 0),
               o_em = o_st + (stop >= 0 ? 2 * (size_t)n * H * sizeof(float) : 0),
               total = o_em + (stop >= 0 ? (size_t)E * sizeof(float) : 0);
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
        // a pass of the output head alone (l0 == layers) uses no rows, positions or mask
        if (trow->data) ggml_backend_tensor_set_async(c->backend, trow, b + o_row, 0, ggml_nbytes(trow));
        if (tpos->data) ggml_backend_tensor_set_async(c->backend, tpos, b + o_pos, 0, ggml_nbytes(tpos));
        if (tmask->data) ggml_backend_tensor_set_async(c->backend, tmask, b + o_mask, 0, ggml_nbytes(tmask));
        if (tem) {
            memcpy(b + o_em, emask, ggml_nbytes(tem));
            ggml_backend_tensor_set_async(c->backend, tem, b + o_em, 0, ggml_nbytes(tem));
        }
        const int64_t t2 = prof ? ggml_time_us() : 0;
        if (ggml_backend_graph_compute_async(c->backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_synchronize(c->backend);
            free(heap); tt_err(err, errlen, "GPU compute failed"); rc = -3; goto done;
        }
        for (int64_t l = l0; sel && l < l_end; l++) {
            ggml_backend_tensor_get_async(c->backend, osel[l], b + o_sel + (size_t)l * n * K * sizeof(int32_t), 0, ggml_nbytes(osel[l]));
            ggml_backend_tensor_get_async(c->backend, ow[l], b + o_w + (size_t)l * n * K * sizeof(float), 0, ggml_nbytes(ow[l]));
        }
        for (int64_t l = l0 + 1; hs_out && l < l_end; l++)
            ggml_backend_tensor_get_async(c->backend, ohs[l], b + o_hs + (size_t)l * n * H * sizeof(float), 0, ggml_nbytes(ohs[l]));
        if (out) ggml_backend_tensor_get_async(c->backend, out, b + o_lg, 0, ggml_nbytes(out));
        if (omid) {
            ggml_backend_tensor_get_async(c->backend, omid, b + o_st, 0, ggml_nbytes(omid));
            ggml_backend_tensor_get_async(c->backend, oend, b + o_st + ggml_nbytes(omid), 0, ggml_nbytes(oend));
        }
        const int64_t t3 = prof ? ggml_time_us() : 0;
        ggml_backend_synchronize(c->backend); // the one wait
        if (prof) {
            const int64_t t4 = ggml_time_us();
            fprintf(stderr, "tidal gpu pass: %d tokens, layers %d-%d: build %.2f ms, allocate and copy %.2f ms, "
                    "submit %.2f ms, wait %.2f ms%s\n", n, l0, (int)(stop >= 0 ? stop : f->layers - 1),
                    (t1 - t0) / 1e3, (t2 - t1) / 1e3, (t3 - t2) / 1e3, (t4 - t3) / 1e3, reuse ? " (graph reused)" : "");
        }
        // only layers l0 .. l_end - 1 are written; the rest of the caller's rows stay as they were
        const size_t ls = (size_t)n * K, lh = (size_t)n * H, nl = (size_t)(l_end - l0);
        if (sel && nl) memcpy(sel + l0 * ls, b + o_sel + l0 * ls * sizeof(int32_t), nl * ls * sizeof(int32_t));
        if (wts && nl) memcpy(wts + l0 * ls, b + o_w + l0 * ls * sizeof(float), nl * ls * sizeof(float));
        if (hs_out && l_end > l0 + 1)
            memcpy(hs_out + (l0 + 1) * lh, b + o_hs + (l0 + 1) * lh * sizeof(float), (size_t)(l_end - l0 - 1) * lh * sizeof(float));
        if (omid) memcpy(stop_out, b + o_st, 2 * lh * sizeof(float));
        if (out) memcpy(logits, b + o_lg, ggml_nbytes(out));
        free(heap);
    }
done:
    if (rc == 0) {
        memcpy(c->last.key, key, sizeof key);
        c->last.g = g; c->last.gf = gf; c->last.tx = tx; c->last.trow = trow; c->last.tpos = tpos;
        c->last.tmask = tmask; c->last.tem = tem; c->last.out = out; c->last.omid = omid; c->last.oend = oend;
        c->last.osel = osel; c->last.ow = ow; c->last.ohs = ohs;
    } else {
        free(osel); free(ow); free(ohs);
        ggml_free(g);
    }
    return rc;
}

void tt_close(tt_ctx * c) {
    if (!c) return;
    if (c->alloc) ggml_gallocr_free(c->alloc);
    if (c->pin) ggml_backend_buffer_free(c->pin);
    if (c->wbuf) ggml_backend_buffer_free(c->wbuf);
    ggml_free(c->wctx);
    ggml_backend_free(c->backend);
    if (c->last.g) ggml_free(c->last.g);
    free(c->last.osel); free(c->last.ow); free(c->last.ohs);
    for (int i = 0; i < 6; i++) free(c->meta[i]);
    free(c->w); free(c->kc); free(c->vc); free(c->map);
    free(c);
}
