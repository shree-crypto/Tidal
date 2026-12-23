// SPDX-License-Identifier: AGPL-3.0-only
// The few XRT calls Tidal needs to run a program on an AMD NPU, as plain C (npu/xrt.rs).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "xrt/experimental/xrt_ini.h"
#include "xrt/experimental/xrt_xclbin.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace {
struct Npu {
    xrt::device device;
    xrt::hw_context context;
    xrt::kernel kernel;
};
struct Program {
    xrt::bo words;
    uint32_t count;
};

template <class F> auto guard(char* err, size_t n, F f) -> decltype(f()) {
    try {
        return f();
    } catch (const std::exception& e) {
        snprintf(err, n, "%s", e.what());
    } catch (...) {
        snprintf(err, n, "unknown error");
    }
    return {};
}
} // namespace

extern "C" {
void* tn_open(const char* xclbin, size_t bytes, char* err, size_t n) {
    return guard(err, n, [&]() -> void* {
        // Windows would otherwise move idle buffers out of the NPU's memory (as FastFlowLM does)
        try {
            xrt::ini::set("Runtime.disable_residency_controller", "true");
        } catch (const std::exception&) {
        }
        xrt::device device(0);
        xrt::xclbin program(std::vector<char>(xclbin, xclbin + bytes));
        device.register_xclbin(program);
        xrt::hw_context context(device, program.get_uuid());
        xrt::kernel kernel(context, "MLIR_AIE");
        return new Npu{device, context, kernel};
    });
}

void* tn_buf(void* npu, size_t bytes, void** map, char* err, size_t n) {
    return guard(err, n, [&]() -> void* {
        auto* c = static_cast<Npu*>(npu);
        auto b = std::make_unique<xrt::bo>(c->device, bytes, xrt::bo::flags::host_only, c->kernel.group_id(3));
        *map = b->map<void*>();
        return b.release();
    });
}

void tn_free(void* buf) { delete static_cast<xrt::bo*>(buf); }

int tn_flush(void* buf, char* err, size_t n) {
    return guard(err, n, [&] {
        static_cast<xrt::bo*>(buf)->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return 1;
    });
}

void* tn_program(void* npu, const uint32_t* words, uint32_t count, char* err, size_t n) {
    return guard(err, n, [&]() -> void* {
        auto* c = static_cast<Npu*>(npu);
        xrt::bo b(c->device, count * 4, xrt::bo::flags::cacheable, c->kernel.group_id(1));
        b.write(words);
        b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return new Program{b, count};
    });
}

// Run one program and wait. 1: done and `y` is readable; 0: failed, see `err`.
int tn_run(void* npu, void* program, void* y, void* x, void* w, char* err, size_t n) {
    return guard(err, n, [&] {
        auto* c = static_cast<Npu*>(npu);
        auto* p = static_cast<Program*>(program);
        auto bo = [](void* b) -> xrt::bo& { return *static_cast<xrt::bo*>(b); };
        auto run = c->kernel(uint64_t{3}, p->words, p->count, bo(y), bo(x), bo(w));
        const auto state = run.wait(std::chrono::milliseconds(2000));
        if (state != ERT_CMD_STATE_COMPLETED) {
            snprintf(err, n, "the NPU did not finish (state %d)", static_cast<int>(state));
            return 0;
        }
        bo(y).sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        return 1;
    });
}
}
