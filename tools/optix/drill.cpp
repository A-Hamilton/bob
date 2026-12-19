// Driver entry point for a grid of polygonal through holes.
#include "cuda_device.h"
#include <cmath>
#include <cstdio>

namespace {
using namespace bob_cuda;
struct DrillStats {
    char device[128];
    char error[2048];
    float init_ms, compute_ms, copy_ms;
    unsigned ordinal;
};
static_assert(sizeof(DrillStats) == 2192);
} // namespace

#ifdef _WIN32
#define BOB_DRILL_API extern "C" __declspec(dllexport)
#else
#define BOB_DRILL_API extern "C" __attribute__((visibility("default")))
#endif

// xy packs plate nodes, hole centers, cutter profile. plan packs holes+1
// offsets, loops indices of all cells, then perimeter exterior node indices.
BOB_DRILL_API int bob_cuda_drill_v1(const char *ptx, unsigned ptSize, const double *xy,
                                    unsigned nodes, unsigned holes, unsigned sides,
                                    const unsigned *plan, unsigned loops, unsigned perimeter,
                                    double low, double high, unsigned ordinal, double *vertices,
                                    unsigned *faces, DrillStats *stats) {
    if (!valid(stats))
        return 1;
    *stats = {};
    try {
        if (!ptx || !ptSize || !valid(xy) || !valid(plan) || !valid(vertices) || !valid(faces))
            throw std::invalid_argument("Invalid drill PTX or input or output buffers");
        if (!holes || holes > 262144 || sides < 3 || sides > 4096 || nodes > (1u << 22) ||
            perimeter < 4 || perimeter > nodes || loops < 4 * holes || loops > (1u << 22) ||
            !std::isfinite(low) || !std::isfinite(high) || low >= high)
            throw std::invalid_argument("Invalid plate dimensions or drill grid");
        unsigned layer = nodes + holes * sides;
        unsigned pairs = loops + 2 * holes * sides + perimeter;
        if (pairs > (1u << 22) || layer > (1u << 22) || plan[0] || plan[holes] != loops)
            throw std::invalid_argument("Invalid drill layout or mesh exceeds 8 Mi triangles");
        for (unsigned i = 0; i < holes; ++i)
            if (plan[i + 1] > loops || plan[i + 1] < plan[i] + 4)
                throw std::invalid_argument("Invalid drill cell offsets");
        for (unsigned i = 0; i < loops + perimeter; ++i)
            if (plan[holes + 1 + i] >= nodes)
                throw std::invalid_argument("Invalid drill boundary index");

        auto start = Clock::now();
        Device device;
        device.init(ordinal, ptx, ptSize, *stats);
        size_t xyBytes = (nodes + holes + sides) * 2 * sizeof(double);
        size_t planBytes = (holes + 1 + loops + perimeter) * sizeof(unsigned);
        size_t vBytes = layer * 6 * sizeof(double), fBytes = pairs * 6 * sizeof(unsigned);
        auto positions = device.alloc(xyBytes), indices = device.alloc(planBytes);
        auto v = device.alloc(vBytes), f = device.alloc(fBytes);
        CU(cuMemcpyHtoD(positions, xy, xyBytes));
        CU(cuMemcpyHtoD(indices, plan, planBytes));
        stats->init_ms = elapsed(start);

        start = Clock::now();
        device.launch("drill_vertices", layer, positions, nodes, holes, sides, indices, loops,
                      perimeter, low, high, v, f);
        device.launch("drill_caps", holes * threads, positions, nodes, holes, sides, indices, f);
        CU(cuCtxSynchronize());
        stats->compute_ms = elapsed(start);

        start = Clock::now();
        CU(cuMemcpyDtoH(vertices, v, vBytes));
        CU(cuMemcpyDtoH(faces, f, fBytes));
        stats->copy_ms = elapsed(start);
        return 0;
    } catch (const std::exception &error) {
        std::snprintf(stats->error, sizeof(stats->error), "%s", error.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof(stats->error), "Unexpected CUDA drill error");
    }
    return 1;
}
