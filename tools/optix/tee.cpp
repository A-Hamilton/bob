// Coordinate events and indexed output for two perpendicular polygonal pipes.
#include "cuda_device.h"
#include "curve.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using namespace bob_cuda;
using U = unsigned;
static_assert(sizeof(U) == 4 && sizeof(CurveStats) == 2200);

// For a multiple of four segments, all four quadrants of Bob's zero-phase
// cylinder use the same reflected arc. Keep exact coordinates on the axes.
std::vector<double> events(const double *p, std::vector<double> &arc) {
    U quarter = U(p[6]) / 4;
    double radii[] = {p[0], p[2], p[4], p[5]};
    constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();
    std::vector<double> positive;
    for (U i = 0; i <= quarter; ++i) {
        double angle = 2.0 * 3.14159265358979323846 * i / p[6];
        double y = i == quarter ? 1.0 : std::sin(angle);
        arc.push_back(y);
        arc.push_back(i == quarter ? 0.0 : std::cos(angle));
        if (!i) continue;
        for (double radius : radii) {
            double v = radius * y;
            // A polygon vertex can coincide with another tube's extreme.
            for (double r : radii)
                if (std::abs(v - r) <= tolerance * r) v = r;
            positive.push_back(v);
        }
    }
    std::sort(positive.begin(), positive.end());
    std::vector<double> ys;
    for (auto it = positive.rbegin(); it != positive.rend(); ++it)
        if (ys.empty() || *it + ys.back() < -tolerance * *it) ys.push_back(-*it);
    U count = U(ys.size());
    ys.push_back(0.0);
    while (count) ys.push_back(-ys[--count]);
    return ys;
}

// The device emits fixed-size strips. At the apex of a section, e.g. y=r,
// a quad reduces to a triangle. Weld exact duplicates only within that row.
void compact(double *v, U *f, U rows, CurveStats &out) {
    U nv = 20 * rows, nt = 36 * (rows - 1);
    std::vector<U> index(nv, ~0u);
    for (U i = 0; i < 3 * nt; ++i) {
        if (f[i] >= nv) throw std::runtime_error("Invalid CUDA tee index");
        index[f[i]] = 0;
    }
    for (U row = 0; row < rows; ++row) {
        U first = out.nverts;
        for (U i = 20 * row; i < 20 * (row + 1); ++i) {
            if (index[i] == ~0u) continue;
            U j = first;
            while (j < out.nverts && (v[3 * j] != v[3 * i] || v[3 * j + 2] != v[3 * i + 2])) ++j;
            if (j == out.nverts) {
                if (i != j) std::copy_n(v + 3 * i, 3, v + 3 * j);
                ++out.nverts;
            }
            index[i] = j;
        }
    }
    for (U i = 0; i < nt; ++i) {
        U a = index[f[3 * i]], b = index[f[3 * i + 1]], c = index[f[3 * i + 2]];
        if (a == b || b == c || a == c) continue;
        f[3 * out.ntris] = a;
        f[3 * out.ntris + 1] = b;
        f[3 * out.ntris + 2] = c;
        ++out.ntris;
    }
    // A hollow three-ended fitting has a single closed genus-two surface.
    if (out.ntris != 2 * out.nverts + 4)
        throw std::runtime_error("Ambiguous or degenerate CUDA tee intersection");
}
} // namespace

BOB_CURVE_API int bob_cuda_tee_v1(const char *ptx, unsigned ptSize, const double *params,
                                 unsigned ordinal, double *vertices, unsigned *faces,
                                 CurveStats *stats) {
    if (!valid(stats)) return 1;
    *stats = {};
    try {
        if (!ptx || !ptSize || !valid(params) || !valid(vertices) || !valid(faces))
            throw std::invalid_argument("Missing CUDA tee PTX or invalid buffer");
        const double *p = params;
        for (U i = 0; i < 7; ++i)
            if (!std::isfinite(p[i]) || p[i] < 1e-12)
                throw std::invalid_argument("Expected finite positive tee dimensions");
        if (p[6] < 4 || p[6] > 4096 || p[6] != std::floor(p[6]) || U(p[6]) % 4)
            throw std::invalid_argument("Tee segments must be a multiple of four in 4..4096");
        if (p[2] >= p[0] || p[5] >= p[4] || p[4] >= p[0] || p[5] >= p[2] ||
            p[1] * 0.5 <= p[2] || p[3] <= p[0])
            throw std::invalid_argument("Expected nested tee radii and three unobstructed rims");

        auto t = Clock::now();
        std::vector<double> arc;
        auto ys = events(p, arc);
        U rows = U(ys.size());
        Device device;
        device.init(ordinal, ptx, ptSize, *stats);
        auto upload = [&](const double *data, size_t count) {
            CUdeviceptr ptr = device.alloc(count * sizeof(double));
            CU(cuMemcpyHtoD(ptr, data, count * sizeof(double)));
            return ptr;
        };
        auto cfg = upload(p, 7), circle = upload(arc.data(), arc.size()), y = upload(ys.data(), rows);
        size_t vb = 60 * rows * sizeof(double), fb = 108 * (rows - 1) * sizeof(U);
        auto v = device.alloc(vb), f = device.alloc(fb);
        stats->init_ms = elapsed(t);
        t = Clock::now();
        device.launch("tee_mesh", rows, cfg, circle, y, rows, v, f);
        CU(cuCtxSynchronize());
        stats->compute_ms = elapsed(t);
        t = Clock::now();
        CU(cuMemcpyDtoH(vertices, v, vb));
        CU(cuMemcpyDtoH(faces, f, fb));
        compact(vertices, faces, rows, *stats);
        stats->copy_ms = elapsed(t);
        return 0;
    } catch (const std::exception &err) {
        std::snprintf(stats->error, sizeof(stats->error), "%s", err.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof(stats->error), "Unexpected CUDA tee error");
    }
    return 1;
}
