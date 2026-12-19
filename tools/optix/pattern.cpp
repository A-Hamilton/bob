// CUDA driver entry point for rigid copies of Bob's triangle soup.
#include "cuda_device.h"
#include <cstdio>

namespace {
using namespace bob_cuda;
struct PatternStats {
    char device[128];
    char error[2048];
    float init_ms, compute_ms, copy_ms;
    unsigned ordinal;
};
static_assert(sizeof(PatternStats) == 2192 && sizeof(float) == 4 && sizeof(double) == 8);
} // namespace

#ifdef _WIN32
#define BOB_PATTERN_API extern "C" __declspec(dllexport)
#else
#define BOB_PATTERN_API extern "C" __attribute__((visibility("default")))
#endif

// Trusted PTX without the NUL, two 3*corners input arrays, 12*copies doubles
// and two 3*corners*copies output arrays. The Python caller verifies disjointness.
BOB_PATTERN_API int bob_cuda_pattern_v1(const char *ptx, unsigned ptSize, const float *vertices,
                                        const float *normals, unsigned corners,
                                        const double *transforms, unsigned copies, unsigned ordinal,
                                        float *points, float *directions, PatternStats *stats) {
    if (!valid(stats)) return 1;
    *stats = {};
    try {
        if (!ptx || !ptSize || !valid(vertices) || !valid(normals) || !valid(transforms) ||
            !valid(points) || !valid(directions))
            throw std::invalid_argument("Missing pattern PTX or invalid input or output buffers");
        if (!copies || copies > 256 || !corners || corners % 3 || corners > (3u << 23) / copies)
            throw std::invalid_argument("Invalid copy count or pattern exceeds 8 Mi triangles");
        auto start = Clock::now();
        Device device;
        device.init(ordinal, ptx, ptSize, *stats);
        const unsigned total = corners * copies;
        const size_t bytes = corners * 3 * sizeof(float);
        const size_t matrixBytes = copies * 12 * sizeof(double);
        auto v = device.alloc(bytes), n = device.alloc(bytes), m = device.alloc(matrixBytes);
        auto outV = device.alloc(bytes * copies), outN = device.alloc(bytes * copies);
        CU(cuMemcpyHtoD(v, vertices, bytes));
        CU(cuMemcpyHtoD(n, normals, bytes));
        CU(cuMemcpyHtoD(m, transforms, matrixBytes));
        stats->init_ms = elapsed(start);

        start = Clock::now();
        device.launch("pattern_expand", total, v, n, corners, m, total, outV, outN);
        CU(cuCtxSynchronize());
        stats->compute_ms = elapsed(start);

        start = Clock::now();
        CU(cuMemcpyDtoH(points, outV, bytes * copies));
        CU(cuMemcpyDtoH(directions, outN, bytes * copies));
        stats->copy_ms = elapsed(start);
        return 0;
    } catch (const std::exception &error) {
        std::snprintf(stats->error, sizeof(stats->error), "%s", error.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof(stats->error), "Unexpected CUDA pattern error");
    }
    return 1;
}
