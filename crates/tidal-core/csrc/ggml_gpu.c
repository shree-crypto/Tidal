// SPDX-License-Identifier: AGPL-3.0-only
// Tidal experts on a ggml GPU backend (Vulkan or CUDA, whichever ggml was built with).
// The MoE graph is the one llama.cpp builds in build_moe_ffn: mul_mat_id over an expert bank,
// swiglu, mul_mat_id, scale by the router weights, sum over the selected experts.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct tg_ctx {
    ggml_backend_t backend;
    ggml_backend_buffer_t bank_buf;
    struct ggml_context * bank_ctx;
    struct ggml_tensor * gate, * up, * down; // [cols, rows, slots] Q4_1
    ggml_gallocr_t alloc;
    ggml_backend_buffer_t pin; // pinned host staging for one layer's inputs and output (may be NULL)
    int64_t hidden, inter;
    int32_t slots;
    int igpu; // shares RAM with the CPU: experts are written straight into its memory
    char name[256];
} tg_ctx;

static void tg_err(char * err, size_t n, const char * m) { if (err && n) snprintf(err, n, "%s", m); }

// one line per GPU ggml can use, "\n"-separated; returns the number of GPUs
int tg_devices(char * out, size_t n) {
    int k = 0; size_t off = 0;
    if (out && n) out[0] = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU &&
            ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        size_t fr = 0, tot = 0; ggml_backend_dev_memory(d, &fr, &tot);
        if (out && off < n) off += snprintf(out + off, n - off, "%s%s: %s (%zu MB)", k ? "\n" : "",
            ggml_backend_dev_name(d), ggml_backend_dev_description(d), tot >> 20);
        k++;
    }
    return k;
}

tg_ctx * tg_open(int64_t hidden, int64_t inter, int32_t slots, char * err, size_t errlen) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!dev) { tg_err(err, errlen, "no GPU found by ggml"); return NULL; }
    tg_ctx * c = calloc(1, sizeof *c);
    c->backend = ggml_backend_dev_init(dev, NULL);
    if (!c->backend) { tg_err(err, errlen, "could not open the GPU"); free(c); return NULL; }
    snprintf(c->name, sizeof c->name, "%s: %s", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    c->igpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
    c->hidden = hidden; c->inter = inter; c->slots = slots;
    struct ggml_init_params p = { 3 * ggml_tensor_overhead(), NULL, true };
    c->bank_ctx = ggml_init(p);
    c->gate = ggml_new_tensor_3d(c->bank_ctx, GGML_TYPE_Q4_1, hidden, inter, slots);
    c->up   = ggml_new_tensor_3d(c->bank_ctx, GGML_TYPE_Q4_1, hidden, inter, slots);
    c->down = ggml_new_tensor_3d(c->bank_ctx, GGML_TYPE_Q4_1, inter, hidden, slots);
    c->bank_buf = ggml_backend_alloc_ctx_tensors(c->bank_ctx, c->backend);
    if (!c->bank_buf) { tg_err(err, errlen, "GPU memory for the expert cache is too small"); ggml_free(c->bank_ctx); ggml_backend_free(c->backend); free(c); return NULL; }
    c->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    return c;
}

const char * tg_name(const tg_ctx * c) { return c->name; }
size_t tg_slot_bytes(const tg_ctx * c) { return c->gate->nb[2] + c->up->nb[2] + c->down->nb[2]; }

// Copy one expert's three matrices (Q4_1 blocks, row-major) to a slot no queued work uses. On an
// integrated GPU this is a plain memcpy, done on return. Otherwise the copy is queued and the caller
// keeps the buffers alive until the next tg_moe returns.
int tg_upload(tg_ctx * c, int32_t slot, const void * gate, const void * up, const void * down) {
    if (slot < 0 || slot >= c->slots) return -1;
    struct ggml_tensor * t[3] = { c->gate, c->up, c->down };
    const void * src[3] = { gate, up, down };
    for (int k = 0; k < 3; k++) {
        if (c->igpu) ggml_backend_tensor_set(t[k], src[k], slot * t[k]->nb[2], t[k]->nb[2]);
        else ggml_backend_tensor_set_async(c->backend, t[k], src[k], slot * t[k]->nb[2], t[k]->nb[2]);
    }
    return 0;
}

// out[t] = sum_k w[t,k] * expert(ids[t,k])(x[t]); x: [n_tokens, hidden], ids/w: [n_tokens, n_used]
int tg_moe(tg_ctx * c, const float * x, int32_t n_tokens, const int32_t * ids, const float * w,
           int32_t n_used, float * out) {
    size_t meta = ggml_tensor_overhead() * (16 + 2 * n_used) + ggml_graph_overhead();
    struct ggml_init_params p = { meta, NULL, true };
    struct ggml_context * g = ggml_init(p);
    struct ggml_tensor * tx = ggml_new_tensor_3d(g, GGML_TYPE_F32, c->hidden, 1, n_tokens);
    struct ggml_tensor * tid = ggml_new_tensor_2d(g, GGML_TYPE_I32, n_used, n_tokens);
    struct ggml_tensor * tw = ggml_new_tensor_3d(g, GGML_TYPE_F32, 1, n_used, n_tokens);
    ggml_set_input(tx); ggml_set_input(tid); ggml_set_input(tw);
    struct ggml_tensor * gt = ggml_mul_mat_id(g, c->gate, tx, tid); // [inter, n_used, n_tokens]
    struct ggml_tensor * ut = ggml_mul_mat_id(g, c->up, tx, tid);
    struct ggml_tensor * a = ggml_swiglu_split(g, gt, ut);
    struct ggml_tensor * y = ggml_mul_mat_id(g, c->down, a, tid);   // [hidden, n_used, n_tokens]
    y = ggml_mul(g, y, tw);
    struct ggml_tensor * sum = ggml_view_2d(g, y, c->hidden, n_tokens, y->nb[2], 0);
    for (int k = 1; k < n_used; k++)
        sum = ggml_add(g, sum, ggml_view_2d(g, y, c->hidden, n_tokens, y->nb[2], k * y->nb[1]));
    if (n_used == 1) sum = ggml_cont(g, sum);
    ggml_set_output(sum);
    struct ggml_cgraph * gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, sum);
    int rc = 0;
    if (!ggml_gallocr_alloc_graph(c->alloc, gf)) { rc = -2; goto done; }
    {
        // queue the inputs, the graph and the read-back, then wait once (llama.cpp's scheduler
        // does the same). ggml's Vulkan backend waits on each copy from ordinary memory, so the
        // copies go through pinned host memory.
        size_t o_id = ggml_nbytes(tx), o_w = o_id + ggml_nbytes(tid), o_out = GGML_PAD(o_w + ggml_nbytes(tw), 64),
               total = o_out + ggml_nbytes(sum);
        if (!c->pin || ggml_backend_buffer_get_size(c->pin) < total) {
            if (c->pin) ggml_backend_buffer_free(c->pin);
            ggml_backend_buffer_type_t ht = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(c->backend));
            c->pin = ht ? ggml_backend_buft_alloc_buffer(ht, total + total / 2) : NULL;
        }
        uint8_t * heap = NULL;
        uint8_t * b = c->pin ? (uint8_t *)ggml_backend_buffer_get_base(c->pin) : (heap = malloc(total));
        memcpy(b, x, ggml_nbytes(tx));
        memcpy(b + o_id, ids, ggml_nbytes(tid));
        memcpy(b + o_w, w, ggml_nbytes(tw));
        ggml_backend_tensor_set_async(c->backend, tx, b, 0, ggml_nbytes(tx));
        ggml_backend_tensor_set_async(c->backend, tid, b + o_id, 0, ggml_nbytes(tid));
        ggml_backend_tensor_set_async(c->backend, tw, b + o_w, 0, ggml_nbytes(tw));
        if (ggml_backend_graph_compute_async(c->backend, gf) != GGML_STATUS_SUCCESS) { free(heap); rc = -3; goto done; }
        ggml_backend_tensor_get_async(c->backend, sum, b + o_out, 0, ggml_nbytes(sum));
        ggml_backend_synchronize(c->backend);
        memcpy(out, b + o_out, ggml_nbytes(sum));
        free(heap);
    }
done:
    if (rc) ggml_backend_synchronize(c->backend); // queued uploads still read the caller's buffers
    ggml_free(g);
    return rc;
}

void tg_close(tg_ctx * c) {
    if (!c) return;
    ggml_gallocr_free(c->alloc);
    if (c->pin) ggml_backend_buffer_free(c->pin);
    ggml_backend_buffer_free(c->bank_buf);
    ggml_free(c->bank_ctx);
    ggml_backend_free(c->backend);
    free(c);
}
