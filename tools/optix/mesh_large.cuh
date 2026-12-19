#pragma once
#include "mesh_fill.cuh"

namespace mesh_fill {
struct Tile {
    double x, y, z, w;
};

// Cache the bounds of 32 consecutive loop vertices. Removing a vertex can
// only shrink the range, so these conservative bounds never need updating.
__device__ inline Tile tileBounds(double2 p) {
    Tile box = {p.x, p.y, p.x, p.y};
    for (unsigned s = 16; s; s >>= 1) {
        box.x = fmin(box.x, __shfl_down_sync(~0u, box.x, s));
        box.y = fmin(box.y, __shfl_down_sync(~0u, box.y, s));
        box.z = fmax(box.z, __shfl_down_sync(~0u, box.z, s));
        box.w = fmax(box.w, __shfl_down_sync(~0u, box.w, s));
    }
    return box;
}

// Upper bound on turn(a,b,q) for q in a projected tile. A conservative
// error allowance keeps tiles reaching an edge at mesh precision.
__device__ inline double upper(const Plane &p, double2 a, double2 b, Tile box) {
    double dx = b.x - a.x, dy = b.y - a.y;
    double ux = dy > 0 ? box.x : box.z, uy = dx < 0 ? box.y : box.w;
    return dx * (uy - a.y) - dy * (ux - a.x) +
           p.uncertainty * 8 *
               (fabs(dx) + fabs(dy) + fabs(box.z - box.x) + fabs(box.w - box.y) + fabs(ux - a.x) +
                fabs(uy - a.y));
}

// All lanes test the same diagonal. Each warp checks a different tile.
// The block vote prevents clipping across a boundary vertex on another tile.
__device__ inline bool largeEar(const Plane &p, const unsigned *loop, unsigned length,
                                const ushort2 *links, const Tile *bounds, const unsigned *active,
                                uint3 f, bool stable) {
    double2 a = p.point(f.x), b = p.point(f.y), c = p.point(f.z);
    double gap = stable ? p.resolution : p.uncertainty;
    double margin = stable ? gap * (fabs(a.x - c.x) + fabs(a.y - c.y)) : 0;
    if (!(p.turn(a, b, c) > margin)) return false;
    double x0 = fmin(a.x, fmin(b.x, c.x)) - gap, x1 = fmax(a.x, fmax(b.x, c.x)) + gap;
    double y0 = fmin(a.y, fmin(b.y, c.y)) - gap, y1 = fmax(a.y, fmax(b.y, c.y)) + gap;
    // Evaluate one tile per thread and use a warp ballot to make a short
    // list of 32-vertex tiles. Skip empty tiles and tiles entirely outside
    // an ear, except those close to a protected diagonal.
    __shared__ unsigned masks[maxLargeLoop / 1024];
    unsigned lane = threadIdx.x % 32, tiles = (length + 31) / 32;
    for (unsigned t = threadIdx.x; t - lane < tiles; t += blockDim.x) {
        bool visit = false;
        if (t < tiles && active[t]) {
            Tile box = bounds[t];
            if (!(box.z < x0 || box.x > x1 || box.w < y0 || box.y > y1) &&
                upper(p, c, a, box) >= -margin)
                visit = (stable && upper(p, a, c, box) >= -margin) ||
                        (upper(p, a, b, box) >= 0 && upper(p, b, c, box) >= 0);
        }
        unsigned ballot = __ballot_sync(~0u, visit);
        if (!lane) masks[t / 32] = ballot;
    }
    __syncthreads();
    bool blocked = false;
    for (unsigned w = 0; w < (tiles + 31) / 32; ++w) {
        // Four warps share a ballot, one warp per set of eight tile indices.
        unsigned mask = masks[w] & (0x11111111u << (threadIdx.x / 32));
        while (mask) {
            unsigned k = (w * 32 + __ffs(mask) - 1) * 32 + lane;
            mask &= mask - 1;
            if (k >= length || links[k].x == 0xffff) continue;
            unsigned i = loop[k];
            if (i == f.x || i == f.y || i == f.z) continue;
            double2 q = p.point(i);
            if (q.x < x0 || q.y < y0 || q.x > x1 || q.y > y1) continue;
            double t = p.turn(c, a, q);
            if ((stable && fabs(t) <= margin && ::dot(p.v[i] - p.v[f.x], p.v[i] - p.v[f.z]) < 0) ||
                (t >= -margin && p.turn(a, b, q) >= 0 && p.turn(b, c, q) >= 0)) {
                blocked = true;
                break;
            }
        }
    }
    return !__syncthreads_or(blocked);
}

// One 128-thread block per large polygon. Use a circular list instead of shifting all
// surviving vertices after every ear. Keeping the first surviving index and
// restarting at the predecessor preserves the serial triangulation order.
__device__ inline bool triangulateLarge(const double3 *verts, uint3 original, unsigned *loop,
                                        unsigned length, uint3 *output, bool reverse) {
    if (length < 3 || length > maxLargeLoop || blockDim.x != 128) return false;
    Plane plane{};
    plane.v = verts;
    if (!plane.setup(original)) return false;

    __shared__ ushort2 links[maxLargeLoop];
    __shared__ Tile bounds[maxLargeLoop / 32];
    __shared__ unsigned active[maxLargeLoop / 32];
    unsigned lane = threadIdx.x % 32;
    for (unsigned i = threadIdx.x; i - lane < length; i += blockDim.x) {
        Tile box = tileBounds(plane.point(loop[i < length ? i : length - 1]));
        unsigned mask = __ballot_sync(~0u, i < length);
        if (!lane) {
            bounds[i / 32] = box;
            active[i / 32] = mask;
        }
        if (i < length)
            links[i] = make_ushort2(i ? i - 1 : length - 1, i + 1 == length ? 0 : i + 1);
    }
    __syncthreads();

    // Valid clipping emits only positive-area triangles. A clockwise or
    // collapsed loop cannot complete that decomposition. Also bound work on
    // pathological polygons so a single block cannot monopolize the display.
    unsigned first = 0, i = 0, missed = 0, n = length;
    constexpr unsigned maxAttempts = 65536, maxExchanges = 512;
    unsigned budget = maxAttempts;
    while (n > 3) {
        if (!budget--) return false;
        ushort2 neighbors = links[i];
        unsigned before = neighbors.x, after = neighbors.y;
        uint3 f = make_uint3(loop[before], loop[i], loop[after]);
        if (largeEar(plane, loop, length, links, bounds, active, f, missed < n)) {
            if (threadIdx.x == 0) {
                output[length - n] = f;
                links[before].y = after;
                links[after].x = before;
                links[i] = make_ushort2(0xffff, 0xffff);
                active[i / 32] &= ~(1u << (i % 32));
            }
            __syncthreads();
            if (i == first) first = after;
            i = before;
            --n;
            missed = 0;
        } else {
            if (++missed == 2 * n) return false;
            i = after;
        }
    }
    uint3 last = make_uint3(loop[first], loop[links[first].y], loop[links[first].x]);
    if (!(plane.turn(plane.point(last.x), plane.point(last.y), plane.point(last.z)) > 0))
        return false;
    unsigned count = length - 2;
    if (!threadIdx.x) output[count - 1] = last;
    __syncthreads();

    // Only the first improvable neighbor can change a diagonal. Find
    // slivers and their neighbors cooperatively, then commit in order.
    __shared__ unsigned firstThin, candidate;
    unsigned start = 0, passes = 0;
    while (start < count) {
        if (!threadIdx.x) {
            firstThin = count;
            candidate = count;
        }
        __syncthreads();
        for (unsigned k = start + threadIdx.x; k < count; k += blockDim.x) {
            if (plane.height(output[k]) <= plane.resolution) {
                atomicMin(&firstThin, k);
                break;
            }
        }
        __syncthreads();
        unsigned thin = firstThin;
        if (thin == count) break;
        if (++passes > maxExchanges) return false;
        uint3 f = output[thin], left, right;
        double h = plane.height(f);
        for (unsigned j = threadIdx.x; j < count; j += blockDim.x) {
            if (j == thin) continue;
            uint3 g = output[j];
            if (g.x != f.x && g.x != f.y && g.x != f.z && g.y != f.x && g.y != f.y && g.y != f.z)
                continue;
            if (plane.exchange(f, g, h, left, right)) {
                atomicMin(&candidate, j);
                break;
            }
        }
        __syncthreads();
        if (!threadIdx.x && candidate < count)
            plane.exchange(f, output[candidate], h, output[thin], output[candidate]);
        __syncthreads();
        start = thin + 1;
    }
    if (reverse) {
        for (unsigned j = threadIdx.x; j < count; j += blockDim.x) {
            uint3 f = output[j];
            output[j] = make_uint3(f.x, f.z, f.y);
        }
    }
    return true;
}
} // namespace mesh_fill
