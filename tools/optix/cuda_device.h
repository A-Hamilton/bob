#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cuda.h>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

// Shared by the native CUDA modeling operations. One private context per call.
namespace bob_cuda {
using Clock = std::chrono::steady_clock;

inline float elapsed(Clock::time_point t) {
    return std::chrono::duration<float, std::milli>(Clock::now() - t).count();
}

inline void check(CUresult code, const char *call) {
    if (code == CUDA_SUCCESS) return;
    const char *error = nullptr;
    cuGetErrorString(code, &error);
    throw std::runtime_error(std::string(call) + ": " + (error ? error : "CUDA error") + " (" +
                             std::to_string(int(code)) + ")");
}
#define CU(call) check((call), #call)

constexpr unsigned threads = 256;
inline unsigned blocks(unsigned n) {
    return (n + threads - 1) / threads;
}

inline CUresult newContext(CUcontext *context, CUdevice gpu) {
#if CUDA_VERSION >= 13000
    return cuCtxCreate(context, nullptr, 0, gpu);
#else
    return cuCtxCreate(context, 0, gpu);
#endif
}

// The optional command can initialize the default device while CPython starts
// and Bob evaluates the script. Transfer ownership only on the calling thread.
struct Startup {
    static inline thread_local Startup *pending = nullptr;
    std::thread worker;
    CUcontext context = nullptr;

    void start() {
        worker = std::thread([this] {
            CUdevice gpu;
            CUcontext ctx;
            if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&gpu, 0) != CUDA_SUCCESS ||
                newContext(&ctx, gpu) != CUDA_SUCCESS) return;
            if (cuCtxPopCurrent(&context) != CUDA_SUCCESS) {
                cuCtxDestroy(ctx);
                context = nullptr;
            }
        });
        pending = this;
    }
    CUcontext take() {
        if (worker.joinable()) worker.join();
        pending = nullptr;
        return std::exchange(context, nullptr);
    }
    ~Startup() {
        if (auto unused = take()) cuCtxDestroy(unused);
    }
};

struct Device {
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    Device() = default;
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    ~Device() {
        // The private context owns the module and every device allocation.
        if (context) cuCtxDestroy(context);
    }
    template <class Stats> void init(unsigned ordinal, const char *ptx, unsigned size, Stats &out) {
        CU(cuInit(0));
        int count = 0;
        CU(cuDeviceGetCount(&count));
        if (ordinal >= unsigned(count))
            throw std::invalid_argument("Invalid CUDA device ordinal " + std::to_string(ordinal));
        CUdevice gpu;
        CU(cuDeviceGet(&gpu, int(ordinal)));
        CU(cuDeviceGetName(out.device, sizeof(out.device), gpu));
        out.device[sizeof(out.device) - 1] = '\0';
        out.ordinal = ordinal;
        if (ordinal == 0 && Startup::pending) context = Startup::pending->take();
        if (context) {
            CU(cuCtxPushCurrent(context));
        } else {
            CU(newContext(&context, gpu));
        }
        CU(cuModuleLoadData(&module, std::string(ptx, size).c_str()));
    }
    CUdeviceptr alloc(size_t bytes) {
        CUdeviceptr p;
        CU(cuMemAlloc(&p, bytes));
        return p;
    }
    template <class... Args> void launch(const char *name, unsigned n, Args... args) {
        launchBlocks(name, blocks(n), threads, args...);
    }
    template <class... Args>
    void launchBlocks(const char *name, unsigned grid, unsigned block, Args... args) {
        CUfunction fn;
        CU(cuModuleGetFunction(&fn, module, name));
        void *params[] = {&args...};
        CU(cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr));
    }
};

template <class T> bool valid(const T *p) {
    return p && reinterpret_cast<uintptr_t>(p) % alignof(T) == 0;
}
} // namespace bob_cuda
