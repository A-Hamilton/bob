// Driver API for exact CSG on coordinate-compressed axis-aligned boxes.
#include "cuda_device.h"
#include <algorithm>
#include <cstdio>
#include <vector>

namespace {
using namespace bob_cuda;
struct BoxStats {
    char device[128], error[2048];
    float init_ms, compute_ms, copy_ms;
    unsigned ordinal, ntris;
};
static_assert(sizeof(BoxStats) == 2196 && sizeof(unsigned) == 4);
constexpr unsigned maxCells = 1u << 24;
constexpr unsigned maxBoxes = 1u << 20;
} // namespace

#ifdef _WIN32
#define BOB_BOX_API extern "C" __declspec(dllexport)
#else
#define BOB_BOX_API extern "C" __attribute__((visibility("default")))
#endif

// bounds contains na + nb rows of six endpoint indices (xyz lower, xyz upper).
// The caller supplies trusted PTX and space for capacity uint32 index triples.
BOB_BOX_API int bob_cuda_box_csg_v1(const char *ptx, unsigned ptSize, const unsigned *bounds,
                                    unsigned na, unsigned nb, unsigned sx, unsigned sy, unsigned sz,
                                    unsigned op, unsigned ordinal, unsigned *triangles,
                                    unsigned capacity, BoxStats *stats) {
    if (!valid(stats)) return 1;
    *stats = {};
    try {
        if (!ptx || !ptSize || !valid(bounds) || !valid(triangles))
            throw std::invalid_argument("Missing PTX or invalid box buffers");
        if (!na || !nb || na > maxBoxes || nb > maxBoxes - na || op > 2)
            throw std::invalid_argument("Invalid box count or Boolean operation");
        if (!sx || !sy || !sz || sx > maxCells / sy / sz)
            throw std::invalid_argument("Compressed box grid exceeds 16 Mi cells");
        unsigned n = sx * sy * sz;
        unsigned vertices = (sx + 1) * (sy + 1) * (sz + 1);
        uint64_t work = 0;
        for (unsigned i = 0; i < na + nb; ++i) {
            const unsigned *p = bounds + 6 * i;
            if (p[0] >= p[3] || p[1] >= p[4] || p[2] >= p[5] || p[3] > sx || p[4] > sy ||
                p[5] > sz)
                throw std::invalid_argument("Invalid compressed box endpoints");
            work += (p[3] - p[0]) * (p[4] - p[1]) * (p[5] - p[2]);
        }
        if (work > (1u << 28))
            throw std::invalid_argument("Excessive overlap between input boxes");

        auto t = Clock::now();
        Device device;
        device.init(ordinal, ptx, ptSize, *stats);
        size_t bytes = 6 * (na + nb) * sizeof(unsigned);
        CUdeviceptr boxes = device.alloc(bytes);
        CU(cuMemcpyHtoD(boxes, bounds, bytes));
        CUdeviceptr cells = device.alloc(n * sizeof(unsigned));
        CUdeviceptr codes = device.alloc(n * sizeof(unsigned));
        std::vector<unsigned> offsets(blocks(n) + 1);
        size_t tableBytes = offsets.size() * sizeof(unsigned);
        CUdeviceptr table = device.alloc(tableBytes);
        CUdeviceptr error = table + tableBytes - sizeof(unsigned);
        CU(cuMemsetD32(cells, 0, n));
        CU(cuMemsetD32(error, 0, 1));
        stats->init_ms = elapsed(t);

        t = Clock::now();
        auto fill = [&](CUdeviceptr p, unsigned count, unsigned bit) {
            unsigned groups = std::max(1u, std::min(blocks(n), 1024u / count));
            device.launch("box_fill", groups * count * threads, p, groups, sx, sy, bit, cells);
        };
        fill(boxes, na, 1);
        fill(boxes + 6 * na * sizeof(unsigned), nb, 2);
        device.launch("box_check", vertices, cells, sx, sy, sz, op, error);
        device.launch("box_surface", n, cells, sx, sy, sz, op, codes, table);
        CU(cuMemcpyDtoH(offsets.data(), table, tableBytes));
        if (offsets.back() & 2)
            throw std::invalid_argument("Non-manifold box result at a shared edge or vertex");
        if (offsets.back() & 1)
            throw std::invalid_argument("Tangent box operands without local volume overlap");
        offsets.pop_back();
        unsigned quads = 0;
        for (unsigned &value : offsets) {
            unsigned count = value;
            value = quads;
            quads += count;
        }
        if (!quads) throw std::invalid_argument("Empty box Boolean result");
        if (quads > capacity / 2 || quads > (1u << 22))
            throw std::invalid_argument("Box Boolean exceeds output capacity or 8 Mi triangles");
        CU(cuMemcpyHtoD(table, offsets.data(), offsets.size() * sizeof(unsigned)));
        size_t outputBytes = 6 * quads * sizeof(unsigned);
        CUdeviceptr output = device.alloc(outputBytes);
        device.launch("box_emit", n, codes, table, sx, sy, n, output);
        CU(cuCtxSynchronize());
        stats->compute_ms = elapsed(t);
        t = Clock::now();
        CU(cuMemcpyDtoH(triangles, output, outputBytes));
        stats->copy_ms = elapsed(t);
        stats->ntris = 2 * quads;
        return 0;
    } catch (const std::exception &err) {
        std::snprintf(stats->error, sizeof(stats->error), "%s", err.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof(stats->error), "Unexpected CUDA box error");
    }
    return 1;
}
