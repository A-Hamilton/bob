#pragma once
#include <cmath>

#ifndef __CUDACC__
struct TerrainStats {
    char device[128];
    char error[2048];
    float init_ms, compute_ms, copy_ms;
    unsigned ordinal, nverts, ntris;
};

#ifdef _WIN32
#define BOB_TERRAIN_API extern "C" __declspec(dllexport)
#else
#define BOB_TERRAIN_API extern "C" __attribute__((visibility("default")))
#endif

// Caller supplies trusted terrain PTX (ptSize excludes the NUL) and aligned,
// contiguous buffers. args = sx, sy, height, seed, ridged, falloff, scale,
// flat.x, flat.y, flat.z. For w = nx + 3, allow w*(ny+1) + w*ny + 2 vertex
// triples and 4*w*ny + 2*w triangle triples, including possible centroid fans.
// The first w*(ny+1) vertices follow Bob's OBJ order. Indices are zero-based.
// On success (0) use nverts and ntris. On failure (1) see stats->error.
BOB_TERRAIN_API int bob_cuda_terrain_v1(const char *ptx, unsigned ptSize, const double *args,
                                        unsigned nx, unsigned ny, unsigned octaves,
                                        unsigned ordinal, double *vertices, unsigned *triangles,
                                        TerrainStats *stats);
#endif

namespace terrain {
struct Grid {
    double sx, sy, height, seed, ridged, falloff, scale, fx, fy, fr;
    unsigned nx, ny, octaves;
};

// Same face classification on the device (quads) and host (end caps).
// Adapted from Bob src/mesh.rt, see ../../LICENSE.
#ifdef __CUDACC__
#define TERRAIN_FN __device__ __forceinline__
#else
#define TERRAIN_FN inline
#endif
struct Point {
    double x, y, z;
};
TERRAIN_FN Point get(const double *v, unsigned i) {
    return {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
}
TERRAIN_FN Point operator-(Point a, Point b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
TERRAIN_FN double dot(Point a, Point b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
TERRAIN_FN Point cross(Point a, Point b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
TERRAIN_FN Point normal(const double *v, const unsigned *f, unsigned count) {
    Point n{};
    for (unsigned i = 0; i < count; ++i) {
        Point a = get(v, f[i]), b = get(v, f[(i + 1) % count]);
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    double length = sqrt(dot(n, n));
    if (length <= 1e-300) return {0, 0, 1};
    double scale = 1.0 / length;
    return {n.x * scale, n.y * scale, n.z * scale};
}
enum Face { Convex, Collinear, Concave };
TERRAIN_FN Face classify(const double *v, const unsigned *f, unsigned count, Point n) {
    Face result = Convex;
    for (unsigned i = 0; i < count; ++i) {
        Point a = get(v, f[i]), b = get(v, f[(i + 1) % count]), c = get(v, f[(i + 2) % count]);
        Point e = b - a, g = c - b;
        double turn = dot(cross(e, g), n);
        double threshold = 1e-9 * (sqrt(dot(e, e)) * sqrt(dot(g, g)));
        if (turn < -threshold) return Concave;
        if (turn <= threshold) result = Collinear;
    }
    return result;
}
#undef TERRAIN_FN
} // namespace terrain
