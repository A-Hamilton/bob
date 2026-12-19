// CUDA driver entry point for Bob's indexed terrain solid. See ../../LICENSE.
#include "cuda_device.h"
#include "terrain.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace terrain;
using namespace bob_cuda;
static_assert(sizeof(Grid) == 96 && sizeof(TerrainStats) == 2200 && sizeof(unsigned) == 4);

// The two end caps can have thousands of vertices. Triangulate them and
// exceptional steep quads using the centroid/ear rules in src/mesh.rt.
struct Mesh {
    double *v;
    unsigned *tris;
    unsigned nv, nt;

    void triangle(unsigned a, unsigned b, unsigned c) {
        tris[3 * nt] = a;
        tris[3 * nt + 1] = b;
        tris[3 * nt + 2] = c;
        ++nt;
    }

    void face(std::vector<unsigned> &f) {
        unsigned count = unsigned(f.size());
        Point n = normal(v, f.data(), count);
        Face type = classify(v, f.data(), count, n);
        if (type == Collinear) {
            double *center = v + 3 * nv;
            std::fill_n(center, 3, 0.0);
            for (unsigned j : f)
                for (unsigned d = 0; d < 3; ++d)
                    center[d] += v[3 * j + d];
            for (unsigned d = 0; d < 3; ++d)
                center[d] *= 1.0 / count;
            for (unsigned i = 0; i < count; ++i)
                triangle(nv, f[i], f[(i + 1) % count]);
            ++nv;
            return;
        }
        while (type == Concave && count > 3) {
            unsigned i = 0;
            for (; i < count; ++i) {
                unsigned ia = f[(i + count - 1) % count], ib = f[i], ic = f[(i + 1) % count];
                Point a = get(v, ia), b = get(v, ib), c = get(v, ic);
                if (dot(cross(b - a, c - b), n) <= 1e-14) continue;
                bool inside = false;
                for (unsigned j : f) {
                    if (j == ia || j == ib || j == ic) continue;
                    Point p = get(v, j);
                    if (dot(cross(b - a, p - a), n) >= 0 && dot(cross(c - b, p - b), n) >= 0 &&
                        dot(cross(a - c, p - c), n) >= 0) {
                        inside = true;
                        break;
                    }
                }
                if (inside) continue;
                triangle(ia, ib, ic);
                f.erase(f.begin() + i);
                break;
            }
            if (i == count) break; // Bob falls back to a fan for degenerate polygons.
            --count;
        }
        for (unsigned i = 1; i + 1 < count; ++i)
            triangle(f[0], f[i], f[i + 1]);
    }

    void finish(unsigned w, unsigned ny, std::vector<unsigned> &special) {
        // A centroid fan can add two triangles per irregular quad. The device
        // output sits that many slots ahead so we can fill the gaps in place.
        unsigned *source = tris + 6 * special.size();
        std::sort(special.begin(), special.end());
        unsigned start = 0;
        auto copyUntil = [&](unsigned q) {
            unsigned count = 2 * (q - start);
            if (count && tris + 3 * nt != source + 6 * start)
                std::memmove(tris + 3 * nt, source + 6 * start, 3 * count * sizeof(unsigned));
            nt += count;
        };
        std::vector<unsigned> f;
        f.reserve(w);
        for (unsigned q : special) {
            if (q < start || q >= w * ny)
                throw std::runtime_error("Invalid or duplicate terrain face index");
            copyUntil(q);
            unsigned column = q / ny, row = q % ny;
            unsigned a = row * w + column, b = row * w + (column + 1) % w;
            f = {a, b, b + w, a + w};
            face(f);
            start = q + 1;
        }
        copyUntil(w * ny);
        f.resize(w);
        for (unsigned i = 0; i < w; ++i)
            f[i] = w - 1 - i;
        face(f);
        f.resize(w);
        for (unsigned i = 0; i < w; ++i)
            f[i] = w * ny + i;
        face(f);
    }
};

} // namespace

BOB_TERRAIN_API int bob_cuda_terrain_v1(const char *ptx, unsigned ptSize, const double *args,
                                        unsigned nx, unsigned ny, unsigned octaves,
                                        unsigned ordinal, double *vertices, unsigned *triangles,
                                        TerrainStats *stats) {
    if (!valid(stats)) return 1;
    *stats = {};
    try {
        if (!ptx || !ptSize || !valid(args) || !valid(vertices) || !valid(triangles))
            throw std::invalid_argument("Missing terrain PTX or invalid input or output buffers");
        if (nx < 2 || nx > 2048 || ny < 2 || ny > 2048 || octaves < 1 || octaves > 12)
            throw std::invalid_argument("Expected terrain dimensions 2..2048 and 1..12 octaves");
        for (unsigned i = 0; i < 10; ++i)
            if (!std::isfinite(args[i])) throw std::invalid_argument("Nonfinite terrain argument");
        Grid s{args[0], args[1], args[2], args[3], args[4], args[5], args[6],
               args[7], args[8], args[9], nx,      ny,      octaves};
        if (s.sx <= 0 || s.sy <= 0 || s.height <= 0)
            throw std::invalid_argument("Terrain size and height must be positive");
        double side = std::max(s.sx, s.sy);
        if (s.scale <= 0) s.scale = side * .3;
        // Each octave doubles the noise frequency. Keep every lattice
        // coordinate representable as a signed 64-bit integer.
        if (std::ldexp(side / s.scale + 16, octaves) >= 0x1p63 ||
            std::abs(s.seed * 3.71 + .5) >= 0x1p63)
            throw std::invalid_argument("Terrain noise coordinates out of range");

        unsigned w = nx + 3, nv = w * (ny + 1), quads = w * ny;
        size_t vBytes = 3 * nv * sizeof(double), tBytes = 6 * quads * sizeof(unsigned);
        Device device;
        auto t = Clock::now();
        device.init(ordinal, ptx, ptSize, *stats);
        CUdeviceptr v = device.alloc(vBytes), indices = device.alloc(tBytes);
        CUdeviceptr ranges = device.alloc(2 * blocks(nv) * sizeof(double));
        CUdeviceptr special = device.alloc((quads + 1) * sizeof(unsigned));
        CU(cuMemsetD32(special, 0, 1));
        stats->init_ms = elapsed(t);

        t = Clock::now();
        device.launch("terrain_grid", nv, s, v, ranges);
        device.launch("terrain_range", 1, blocks(nv), ranges);
        device.launch("terrain_shape", nv, s, v, ranges);
        device.launch("terrain_quads", quads, s, v, indices, special);
        CU(cuCtxSynchronize());
        stats->compute_ms = elapsed(t);

        t = Clock::now();
        unsigned count;
        CU(cuMemcpyDtoH(&count, special, sizeof(count)));
        if (count > quads) throw std::runtime_error("Invalid terrain exception count");
        std::vector<unsigned> exceptions(count);
        if (count)
            CU(cuMemcpyDtoH(exceptions.data(), special + sizeof(unsigned),
                            count * sizeof(unsigned)));
        CU(cuMemcpyDtoH(vertices, v, vBytes));
        CU(cuMemcpyDtoH(triangles + 6 * count, indices, tBytes));
        Mesh mesh{vertices, triangles, nv, 0};
        mesh.finish(w, ny, exceptions);
        stats->copy_ms = elapsed(t);
        stats->nverts = mesh.nv;
        stats->ntris = mesh.nt;
        return 0;
    } catch (const std::exception &err) {
        std::snprintf(stats->error, sizeof(stats->error), "%s", err.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof(stats->error), "Unexpected CUDA terrain error");
    }
    return 1;
}
