// Host side of the ROCm/HIP bridge. The C ABI is synchronous: hip_render copies
// the input slices, waits for the kernels and fills RGBA before returning.
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#include "kernels/Shared.hip"
#include "kernels/Random.hip"
#include "kernels/BSDF.hip"
#include "kernels/Materials.hip"
#include "kernels/Lights.hip"
#include "kernels/Intersect.hip"
#include "kernels/Trace.hip"
#include "kernels/Denoise.hip"
#include "kernels/Finish.hip"

typedef struct { const void *bytes; size_t length; } Blob;
typedef struct { double build_ms, trace_ms, finish_ms; char name[128]; } Timings;

static_assert(sizeof(float4) == 16, "float4 layout");
static_assert(sizeof(uint4) == 16, "uint4 layout");
static_assert(sizeof(Config) == 256, "Config layout");
static_assert(sizeof(RawMat) == 192, "RawMat layout");
static_assert(sizeof(Emitter) == 16, "Emitter layout");
static_assert(sizeof(Output) == 48, "Output layout");
static_assert(sizeof(Attr) == 48, "Attr layout");
static_assert(sizeof(Light) == 112, "Light layout");
static_assert(sizeof(ImageInfo) == 16, "ImageInfo layout");
static_assert(sizeof(BvhNode) == 48, "BvhNode layout");

enum {
    BufCfg, BufVertices, BufAttrs, BufEdges, BufMaterials, BufLights,
    BufEmitters, BufImages, BufPixels, BufNodes, BufOrder, BufCount
};

static int fail(char *error, size_t cap, const char *message) {
    if (error && cap) snprintf(error, cap, "%s", message);
    return 1;
}

static int fail_hip(char *error, size_t cap, const char *what, hipError_t e) {
    if (error && cap) snprintf(error, cap, "%s: %s", what, hipGetErrorString(e));
    return 1;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) * 1e-6;
}

static uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }

extern "C" int bob_device(char *name, size_t capacity) {
    if (!name || !capacity) return 1;
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess) return fail_hip(name, capacity, "HIP device query", e);
    if (count < 1) return fail(name, capacity, "No ROCm GPU found. Use --cpu for the reference renderer.");
    hipDeviceProp_t prop;
    e = hipGetDeviceProperties(&prop, 0);
    if (e != hipSuccess) return fail_hip(name, capacity, "HIP device properties", e);
    snprintf(name, capacity, "%s (%s)", prop.name, prop.gcnArchName);
    return 0;
}

extern "C" int bob_render(const Blob *buffers, const float *settings, uint32_t denoise,
                          uint8_t *rgba, Timings *timings, char *error, size_t error_cap) {
    int status = 1;
    char msg[512];
    msg[0] = 0;
    void *dev[BufCount];
    void *d_pix = nullptr;
    void *d_a = nullptr;
    void *d_b = nullptr;
    void *d_c = nullptr;
    void *d_out = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    dim3 block(8, 8), full_grid(1, 1);
    const Config *d_cfg = nullptr;
    const Output *d_outputs = nullptr;
    uint32_t budget = 0, batch = 0, tileW = 0, tileH = 0;
    float4 st = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float trace_ms = 0.0f, finish_ms = 0.0f;
    for (int i = 0; i < BufCount; ++i) dev[i] = nullptr;

    if (error && error_cap) error[0] = 0;
    if (!buffers || !settings || !rgba || !timings)
        return fail(error, error_cap, "Invalid ROCm bridge arguments");
    memset(timings, 0, sizeof(*timings));
    if (!buffers[BufCfg].bytes || buffers[BufCfg].length < 16 * 16)
        return fail(error, error_cap, "Missing ROCm scene configuration");

    const uint8_t *cfg_bytes = (const uint8_t *)buffers[BufCfg].bytes;
    uint32_t layout[8];
    memcpy(layout, cfg_bytes + 5 * 16, sizeof(layout));
    const uint32_t width = layout[0], height = layout[1], samples = layout[2], bounces = layout[3];
    const uint32_t nlights = layout[5], nemitters = layout[6], triangles = layout[7];
    const size_t count = (size_t)width * height;
    if (!count || count > (1u << 25) || !samples || samples > (1u << 16))
        return fail(error, error_cap, "Invalid ROCm resolution or sample count");
    if (buffers[BufVertices].length < (size_t)triangles * 48 ||
        buffers[BufAttrs].length < (size_t)triangles * 48 ||
        buffers[BufLights].length < (size_t)nlights * 112 ||
        buffers[BufEmitters].length < (size_t)nemitters * 16)
        return fail(error, error_cap, "Incomplete ROCm triangle, light or emitter data");
    for (int i = 0; i < BufCount; ++i) {
        if (buffers[i].length && !buffers[i].bytes)
            return fail(error, error_cap, "Invalid ROCm input buffer");
    }

    hipError_t e;
    int device = 0;
    hipDeviceProp_t prop;
    e = hipGetDevice(&device);
    if (e != hipSuccess) return fail_hip(error, error_cap, "HIP device", e);
    e = hipGetDeviceProperties(&prop, device);
    if (e != hipSuccess) return fail_hip(error, error_cap, "HIP device properties", e);

    const double t_upload = now_ms();
    for (int i = 0; i < BufCount; ++i) {
        size_t len = buffers[i].length;
        size_t alloc = len ? (len + 15) / 16 * 16 : 16;
        e = hipMalloc(&dev[i], alloc);
        if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP allocation of buffer %d: %s", i, hipGetErrorString(e)); goto cleanup; }
        if (len) {
            e = hipMemcpy(dev[i], buffers[i].bytes, len, hipMemcpyHostToDevice);
            if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP upload of buffer %d: %s", i, hipGetErrorString(e)); goto cleanup; }
        }
    }
    e = hipMalloc(&d_pix, count * sizeof(Output));
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP allocation of the path accumulation buffer: %s", hipGetErrorString(e)); goto cleanup; }
    e = hipMalloc(&d_a, count * sizeof(float4));
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP allocation of the image buffer: %s", hipGetErrorString(e)); goto cleanup; }
    if (denoise || settings[2] > 0.0f) {
        e = hipMalloc(&d_b, count * sizeof(float4));
        if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP allocation of the image scratch buffer: %s", hipGetErrorString(e)); goto cleanup; }
    }
    if (settings[2] > 0.0f) {
        e = hipMalloc(&d_c, count * sizeof(float4));
        if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP allocation of the bloom scratch buffer: %s", hipGetErrorString(e)); goto cleanup; }
    }
    e = hipMalloc(&d_out, count * 4);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP allocation of the output buffer: %s", hipGetErrorString(e)); goto cleanup; }
    timings->build_ms = now_ms() - t_upload;

    e = hipEventCreate(&ev0);
    if (e == hipSuccess) e = hipEventCreate(&ev1);
    if (e == hipSuccess) e = hipEventCreate(&ev2);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP event creation: %s", hipGetErrorString(e)); goto cleanup; }

    block = dim3(BOB_BX, BOB_BY);
    full_grid = dim3((width + BOB_BX - 1) / BOB_BX, (height + BOB_BY - 1) / BOB_BY);
    d_cfg = (const Config *)dev[BufCfg];
    d_outputs = (const Output *)d_pix;

    e = hipEventRecord(ev0, 0);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP trace start event: %s", hipGetErrorString(e)); goto cleanup; }

    // Limit both samples and pixel area per submission for the GPU watchdog.
    budget = max_u32(4096u, (2u << 20) * 6u / max_u32(6u, bounces));
    batch = min_u32(64u, max_u32(1u, budget / (uint32_t)count));
    tileW = min_u32(width, 4096u);
    tileH = min_u32(height, budget / (batch * tileW));
    for (uint32_t s = 0; s < samples; s += batch) {
        for (uint32_t y = 0; y < height; y += tileH) {
            for (uint32_t x = 0; x < width; x += tileW) {
                const uint32_t tw = min_u32(tileW, width - x);
                const uint32_t th = min_u32(tileH, height - y);
                const dim3 grid((tw + BOB_BX - 1) / BOB_BX, (th + BOB_BY - 1) / BOB_BY);
                const uint4 job = make_uint4(s, min_u32(batch, samples - s), x, y);
                const uint4 tile = make_uint4(tw, th, 0, 0);
                trace_pixels<<<grid, block, 0, 0>>>(
                    d_cfg, (const float4 *)dev[BufVertices], (const Attr *)dev[BufAttrs],
                    (const float4 *)dev[BufEdges], (const RawMat *)dev[BufMaterials],
                    (const Light *)dev[BufLights], (const Emitter *)dev[BufEmitters],
                    (const ImageInfo *)dev[BufImages], (const float4 *)dev[BufPixels],
                    (const BvhNode *)dev[BufNodes], (const uint32_t *)dev[BufOrder],
                    (Output *)d_pix, job, tile);
            }
        }
    }
    e = hipGetLastError();
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP trace launch: %s", hipGetErrorString(e)); goto cleanup; }
    e = hipEventRecord(ev1, 0);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP trace end event: %s", hipGetErrorString(e)); goto cleanup; }

    st = make_float4(settings[0], settings[1], settings[2], settings[3]);
    if (denoise) {
        denoise_prepare<<<full_grid, block, 0, 0>>>(d_cfg, d_outputs, (float4 *)d_a);
        for (uint32_t step = 1; step <= 8; step *= 2) {
            const bool odd = step == 2 || step == 8;
            denoise_atrous<<<full_grid, block, 0, 0>>>(d_cfg, d_outputs,
                (const float4 *)(odd ? d_b : d_a), (float4 *)(odd ? d_a : d_b), step);
        }
    } else {
        resolve_color<<<full_grid, block, 0, 0>>>(d_cfg, st, d_outputs, (float4 *)d_a);
    }
    if (settings[2] > 0.0f) {
        bloom_start<<<full_grid, block, 0, 0>>>(d_cfg, st, (float4 *)d_a, (float4 *)d_b);
        for (uint32_t pass = 0; pass < 12; ++pass) {
            bloom_pass<<<full_grid, block, 0, 0>>>(d_cfg, st,
                (const float4 *)((pass & 1u) ? d_c : d_b),
                (float4 *)((pass & 1u) ? d_b : d_c), (float4 *)d_a, pass);
        }
    }
    finish_image<<<full_grid, block, 0, 0>>>(d_cfg, st, (const float4 *)d_a, (uchar4 *)d_out);
    e = hipGetLastError();
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP finish launch: %s", hipGetErrorString(e)); goto cleanup; }
    e = hipEventRecord(ev2, 0);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP finish event: %s", hipGetErrorString(e)); goto cleanup; }
    e = hipEventSynchronize(ev2);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP render: %s", hipGetErrorString(e)); goto cleanup; }
    e = hipEventElapsedTime(&trace_ms, ev0, ev1);
    if (e == hipSuccess) e = hipEventElapsedTime(&finish_ms, ev1, ev2);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP timing: %s", hipGetErrorString(e)); goto cleanup; }
    e = hipMemcpy(rgba, d_out, count * 4, hipMemcpyDeviceToHost);
    if (e != hipSuccess) { snprintf(msg, sizeof msg, "HIP download of the image: %s", hipGetErrorString(e)); goto cleanup; }
    snprintf(timings->name, sizeof(timings->name), "%s (%s)", prop.name, prop.gcnArchName);
    timings->trace_ms = (double)trace_ms;
    timings->finish_ms = (double)finish_ms;
    status = 0;

cleanup:
    for (int i = 0; i < BufCount; ++i) if (dev[i]) (void)hipFree(dev[i]);
    if (d_pix) (void)hipFree(d_pix);
    if (d_a) (void)hipFree(d_a);
    if (d_b) (void)hipFree(d_b);
    if (d_c) (void)hipFree(d_c);
    if (d_out) (void)hipFree(d_out);
    if (ev0) (void)hipEventDestroy(ev0);
    if (ev1) (void)hipEventDestroy(ev1);
    if (ev2) (void)hipEventDestroy(ev2);
    if (status != 0) {
        if (error && error_cap) snprintf(error, error_cap, "%s", msg[0] ? msg : "ROCm render failed");
        return 1;
    }
    return 0;
}
