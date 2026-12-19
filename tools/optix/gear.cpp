// CUDA driver host for Bob's straight, vertically beveled display gears.
#include "cuda_device.h"
#include "curve.h"
#include <cmath>
#include <cstdio>

namespace {
using namespace bob_cuda;

unsigned count(double v, unsigned lo, unsigned hi) {
    if (v < lo || v > hi || v != std::floor(v))
        throw std::invalid_argument("Invalid gear tooth, bevel or cylinder segment count");
    return static_cast<unsigned>(v);
}

struct Layout {
    unsigned root, teeth, bevel, bore, layer;
};

Layout checkGear(const double *p) {
    for (unsigned i = 0; i < 15; ++i)
        if (!std::isfinite(p[i]) || std::abs(p[i]) > 1e30)
            throw std::invalid_argument("Invalid gear dimensions");
    unsigned root = count(p[2], 3, 4096), teeth = count(p[3], 3, 256);
    unsigned bevel = count(p[8], 1, 64), bore = count(p[10], 3, 4096);
    constexpr double pi = 3.14159265358979323846;
    double r = p[0], z = p[1] / 2, h = p[5] / 2, inner = p[6] - p[4] / 2;
    double tip = p[6] + p[4] / 2, w = p[7], apothem = r * std::cos(pi / root);
    if (r <= 0 || z <= 0 || h <= 0 || h >= r || inner <= 0 || w <= 0 || w >= h || w >= p[4] / 2)
        throw std::invalid_argument("Invalid gear root, thickness or tooth bevel");

    // Require two separate straight-flank intersections for each tooth. The
    // root apothem bounds every chord regardless of tooth phase. The cap fan
    // point must see the entire intervening arc from outside its support lines.
    double alpha = std::asin(h / r), delta = pi / root;
    if (std::hypot(inner + w, h) >= apothem || tip - w <= r || std::atan2(h, inner) >= pi / teeth ||
        alpha <= delta || alpha + delta >= pi / teeth ||
        (r + tip) * .5 * std::cos(alpha + delta) <= apothem)
        throw std::invalid_argument("Unsupported gear: overlapping teeth or incomplete flank cuts");
    for (unsigned t = 0; t < teeth; ++t) {
        for (double angle : {2 * pi * t / teeth - alpha, 2 * pi * t / teeth + alpha}) {
            double edge = angle * root / (2 * pi);
            if (std::abs(edge - std::round(edge)) < 1e-8)
                throw std::invalid_argument("Unsupported gear: tooth intersects a root vertex");
        }
    }
    if (p[11] <= 0 || p[11] >= p[9] || p[12] <= p[9] || p[13] <= 0 || p[14] >= z ||
        p[14] + p[13] < z)
        throw std::invalid_argument("Expected a widening countersink crossing the top of the gear");
    double slope = (p[12] - p[11]) / p[13];
    double seam = p[14] + (p[9] - p[11]) / slope;
    double rim = p[11] + (z - p[14]) * slope;
    if (!(seam > -z && seam < z && rim > p[9] && rim < apothem))
        throw std::invalid_argument("Unsupported gear bore or countersink intersection");
    return {root, teeth, bevel, bore, root + teeth * (2 * bevel + 5)};
}
} // namespace

BOB_CURVE_API int bob_cuda_gear_v1(const char *ptx, unsigned ptSize, const double *params,
                                   unsigned ordinal, double *vertices, unsigned *faces,
                                   CurveStats *stats) {
    if (!valid(stats))
        return 1;
    *stats = {};
    try {
        if (!ptx || !ptSize || !valid(params) || !valid(vertices) || !valid(faces))
            throw std::invalid_argument("Missing gear PTX or invalid buffers");
        Layout g = checkGear(params);
        unsigned nv = 2 * g.layer + 3 * g.bore, nt = 2 * nv;
        size_t vBytes = nv * 3 * sizeof(double), fBytes = nt * 3 * sizeof(unsigned);
        Device device;
        auto start = Clock::now();
        device.init(ordinal, ptx, ptSize, *stats);
        auto p = device.alloc(15 * sizeof(double));
        auto v = device.alloc(vBytes), f = device.alloc(fBytes);
        auto edges = device.alloc((g.root + g.teeth * 2) * 2 * sizeof(unsigned));
        CU(cuMemcpyHtoD(p, params, 15 * sizeof(double)));
        stats->init_ms = elapsed(start);

        start = Clock::now();
        device.launch("gear_vertices", g.layer + g.bore, p, v, edges);
        device.launch("gear_clip", g.teeth, p, v, edges);
        device.launch("gear_faces", g.layer + g.bore, p, edges, f);
        CU(cuCtxSynchronize());
        stats->compute_ms = elapsed(start);

        start = Clock::now();
        CU(cuMemcpyDtoH(vertices, v, vBytes));
        CU(cuMemcpyDtoH(faces, f, fBytes));
        stats->copy_ms = elapsed(start);
        stats->nverts = nv;
        stats->ntris = nt;
        return 0;
    } catch (const std::exception &err) {
        std::snprintf(stats->error, sizeof(stats->error), "%s", err.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof(stats->error), "Unexpected CUDA gear error");
    }
    return 1;
}
