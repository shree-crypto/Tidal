// SPDX-License-Identifier: AGPL-3.0-only
// Minimal PJRT client: load an accelerator plugin (libtpu.so for TPUs, the Neuron PJRT plugin
// for Trainium/Inferentia, any other PJRT plugin), create a client, compile a StableHLO matmul
// and run it. Uses the OpenXLA PJRT C API (vendor/pjrt, Apache-2.0). Untested on real devices.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pjrt_c_api.h"

static const PJRT_Api *api;
static PJRT_Client *client;
static PJRT_Device *device;

static int fail(PJRT_Error *e, char *err, int len) {
    if (!e) return 0;
    PJRT_Error_Message_Args m = {.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = e};
    api->PJRT_Error_Message(&m);
    snprintf(err, len, "%.*s", (int)m.message_size, m.message);
    PJRT_Error_Destroy_Args d = {.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE, .error = e};
    api->PJRT_Error_Destroy(&d);
    return -1;
}

static int await_event(PJRT_Event *ev, char *err, int len) {
    if (!ev) return 0;
    PJRT_Event_Await_Args a = {.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE, .event = ev};
    int r = fail(api->PJRT_Event_Await(&a), err, len);
    PJRT_Event_Destroy_Args d = {.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = ev};
    api->PJRT_Event_Destroy(&d);
    return r;
}

// Returns 0 on success. `info` gets "platform N devices (api X.Y, plugin X.Y)".
int tidal_pjrt_open(const char *path, char *info, int ilen, char *err, int len) {
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { snprintf(err, len, "dlopen %s: %s", path, dlerror()); return -1; }
    const PJRT_Api *(*get)(void) = (const PJRT_Api *(*)(void))dlsym(h, "GetPjrtApi");
    if (!get) { snprintf(err, len, "%s has no GetPjrtApi", path); return -1; }
    api = get();
    if (!api) { snprintf(err, len, "GetPjrtApi returned NULL"); return -1; }
    if (api->pjrt_api_version.major_version != PJRT_API_MAJOR) {
        snprintf(err, len, "plugin PJRT API %d.%d, Tidal built for %d.%d",
                 api->pjrt_api_version.major_version, api->pjrt_api_version.minor_version,
                 PJRT_API_MAJOR, PJRT_API_MINOR);
        return -1;
    }
    PJRT_Plugin_Initialize_Args pi = {.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
    if (fail(api->PJRT_Plugin_Initialize(&pi), err, len)) return -1;
    PJRT_Client_Create_Args c = {.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE};
    if (fail(api->PJRT_Client_Create(&c), err, len)) return -1;
    client = c.client;
    PJRT_Client_PlatformName_Args pn = {.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE,
                                        .client = client};
    if (fail(api->PJRT_Client_PlatformName(&pn), err, len)) return -1;
    PJRT_Client_AddressableDevices_Args ad = {
        .struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE, .client = client};
    if (fail(api->PJRT_Client_AddressableDevices(&ad), err, len)) return -1;
    if (ad.num_addressable_devices == 0) { snprintf(err, len, "no addressable devices"); return -1; }
    device = ad.addressable_devices[0];
    snprintf(info, ilen, "%.*s, %zu devices (plugin API %d.%d, Tidal %d.%d)",
             (int)pn.platform_name_size, pn.platform_name, ad.num_addressable_devices,
             api->pjrt_api_version.major_version, api->pjrt_api_version.minor_version,
             PJRT_API_MAJOR, PJRT_API_MINOR);
    return 0;
}

// Serialized xla.CompileOptionsProto: executable_build_options { device_ordinal: -1
// num_replicas: 1 num_partitions: 1 }.
static const char COMPILE_OPTS[] = {
    0x1a, 0x0f, 0x08, (char)0xff, (char)0xff, (char)0xff, (char)0xff, (char)0xff, (char)0xff,
    (char)0xff, (char)0xff, (char)0xff, 0x01, 0x20, 0x01, 0x28, 0x01};

// Compile y[n,rows] = x[n,cols] . W[rows,cols]^T in f32.
int tidal_pjrt_compile_matmul(int64_t rows, int64_t cols, int64_t n, void **exe, char *err,
                              int len) {
    char code[1024];
    int m = snprintf(code, sizeof code,
        "module @tidal_matmul {\n"
        "  func.func public @main(%%w: tensor<%ldx%ldxf32>, %%x: tensor<%ldx%ldxf32>) -> tensor<%ldx%ldxf32> {\n"
        "    %%0 = stablehlo.dot_general %%x, %%w, contracting_dims = [1] x [1] : "
        "(tensor<%ldx%ldxf32>, tensor<%ldx%ldxf32>) -> tensor<%ldx%ldxf32>\n"
        "    return %%0 : tensor<%ldx%ldxf32>\n  }\n}\n",
        (long)rows, (long)cols, (long)n, (long)cols, (long)n, (long)rows, (long)n, (long)cols,
        (long)rows, (long)cols, (long)n, (long)rows, (long)n, (long)rows);
    PJRT_Program p = {.struct_size = PJRT_Program_STRUCT_SIZE, .code = code, .code_size = (size_t)m,
                      .format = "mlir", .format_size = 4};
    PJRT_Client_Compile_Args a = {.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
                                  .client = client, .program = &p,
                                  .compile_options = COMPILE_OPTS,
                                  .compile_options_size = sizeof COMPILE_OPTS};
    if (fail(api->PJRT_Client_Compile(&a), err, len)) return -1;
    *exe = a.executable;
    return 0;
}

// Copy a row-major f32 [d0, d1] array to the device.
int tidal_pjrt_upload(const float *data, int64_t d0, int64_t d1, void **buf, char *err, int len) {
    int64_t dims[2] = {d0, d1};
    PJRT_Client_BufferFromHostBuffer_Args a = {
        .struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE, .client = client,
        .data = data, .type = PJRT_Buffer_Type_F32, .dims = dims, .num_dims = 2,
        .host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes,
        .device = device};
    if (fail(api->PJRT_Client_BufferFromHostBuffer(&a), err, len)) return -1;
    if (await_event(a.done_with_host_buffer, err, len)) return -1;
    *buf = a.buffer;
    return 0;
}

void tidal_pjrt_free(void *buf) {
    PJRT_Buffer_Destroy_Args d = {.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE,
                                  .buffer = (PJRT_Buffer *)buf};
    api->PJRT_Buffer_Destroy(&d);
}

// Run a compiled matmul: w is a device buffer [rows, cols], x is host [n, cols], out [n, rows].
int tidal_pjrt_matmul(void *exe, void *w, const float *x, int64_t n, int64_t cols, float *out,
                      size_t out_bytes, char *err, int len) {
    void *xb;
    if (tidal_pjrt_upload(x, n, cols, &xb, err, len)) return -1;
    PJRT_Buffer *args[2] = {(PJRT_Buffer *)w, (PJRT_Buffer *)xb};
    PJRT_Buffer *const *arg_lists[1] = {args};
    PJRT_Buffer *outs[1] = {0};
    PJRT_Buffer **out_lists[1] = {outs};
    PJRT_Event *done[1] = {0};
    PJRT_ExecuteOptions o = {.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE};
    PJRT_LoadedExecutable_Execute_Args a = {
        .struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
        .executable = (PJRT_LoadedExecutable *)exe, .options = &o, .argument_lists = arg_lists,
        .num_devices = 1, .num_args = 2, .output_lists = out_lists,
        .device_complete_events = done};
    int r = fail(api->PJRT_LoadedExecutable_Execute(&a), err, len);
    if (!r) r = await_event(done[0], err, len);
    if (!r) {
        PJRT_Buffer_ToHostBuffer_Args t = {.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE,
                                           .src = outs[0], .dst = out, .dst_size = out_bytes};
        r = fail(api->PJRT_Buffer_ToHostBuffer(&t), err, len);
        if (!r) r = await_event(t.event, err, len);
    }
    if (outs[0]) tidal_pjrt_free(outs[0]);
    tidal_pjrt_free(xb);
    return r;
}
