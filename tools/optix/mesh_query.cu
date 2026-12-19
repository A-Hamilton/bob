// Segment crossings and point-in-solid queries for two closed triangle meshes.
// Compile in double precision, without fast math or contraction.
using U = unsigned;
using V = double3;
struct Node {
    V lo, hi;
    U skip, begin, count, padding;
};
struct View {
    const V *v;
    const uint3 *f;
    const uint4 *edges;
    const U *order;
    const Node *nodes;
};
struct Hit {
    U edge, face;
    double t;
};
static_assert(sizeof(Node) == 64 && sizeof(View) == 40 && sizeof(Hit) == 16);

#define D static __device__ __forceinline__
D V operator-(V a, V b) { return make_double3(a.x - b.x, a.y - b.y, a.z - b.z); }
D V operator+(V a, V b) { return make_double3(a.x + b.x, a.y + b.y, a.z + b.z); }
D V operator*(V a, double s) { return make_double3(a.x * s, a.y * s, a.z * s); }
D V cross(V a, V b) {
    return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
D double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D double sizeOf(V v) { return fmax(fabs(v.x), fmax(fabs(v.y), fabs(v.z))); }

struct Segment {
    V origin, delta, inv;
};
D Segment segment(V p, V d) {
    return {p, d, make_double3(d.x ? 1.0 / d.x : 0, d.y ? 1.0 / d.y : 0, d.z ? 1.0 / d.z : 0)};
}
D bool slab(double lo, double hi, double inv, double &start, double &end) {
    if (inv == 0) return lo <= 0 && hi >= 0;
    double a = lo * inv, b = hi * inv;
    start = fmax(start, fmin(a, b));
    end = fmin(end, fmax(a, b));
    return start <= end + 1e-14;
}
D bool overlaps(const Segment &s, const Node &box) {
    V lo = box.lo - s.origin, hi = box.hi - s.origin;
    double a = 0, b = 1;
    return slab(lo.x, hi.x, s.inv.x, a, b) && slab(lo.y, hi.y, s.inv.y, a, b) &&
           slab(lo.z, hi.z, s.inv.z, a, b);
}

// Project onto the triangle's dominant plane. When a whole segment lies
// in that plane, clip against all three half-spaces before reporting contact.
// Overlapping bounding boxes alone do not imply a coplanar intersection.
D double orient(V a, V b, U axis) {
    if (axis == 0) return a.y * b.z - a.z * b.y;
    if (axis == 1) return a.z * b.x - a.x * b.z;
    return a.x * b.y - a.y * b.x;
}
constexpr U contact = ~0u, coplanar = ~1u;
D U intersect(const Segment &s, V a, V b, V c, double &t) {
    V ab = b - a, ac = c - a, n = cross(ab, ac), o = s.origin - a;
    double norm = sizeOf(n);
    if (!(norm > 0) || !isfinite(norm)) return contact;
    double scale = fmax(fmax(sizeOf(ab), sizeOf(ac)), fmax(sizeOf(o), sizeOf(s.delta)));
    double eps = scale * 0x1p-44, plane = eps * norm;
    double da = dot(n, o), db = dot(n, o + s.delta);
    if ((da > plane && db > plane) || (da < -plane && db < -plane)) return 0;
    bool flat = fabs(da) <= plane && fabs(db) <= plane;
    bool boundary = fabs(da) <= plane || fabs(db) <= plane;
    // Compare signs directly. Multiplying signed distances can underflow
    // for small units even when the individual distances are representable.
    bool opposite = (da < 0 && db > 0) || (da > 0 && db < 0);
    t = opposite ? da / (da - db) : (fabs(da) < fabs(db) ? 0.0 : 1.0);
    U axis = norm == fabs(n.x) ? 0 : norm == fabs(n.y) ? 1 : 2;
    double sign = copysign(1.0, axis == 0 ? n.x : axis == 1 ? n.y : n.z);
    double low = 0, high = 1;
    V edges[] = {ab, c - b, a - c}, offsets[] = {o, s.origin - b, s.origin - c};
#pragma unroll
    for (U j = 0; j < 3; ++j) {
        double tol = eps * sizeOf(edges[j]);
        if (!flat) {
            double side = sign * orient(edges[j], offsets[j] + s.delta * t, axis);
            if (side < -tol) return 0;
            if (side <= tol) boundary = true;
        } else {
            double x = sign * orient(edges[j], offsets[j], axis) + tol;
            double y = sign * orient(edges[j], offsets[j] + s.delta, axis) + tol;
            if (x < 0 && y < 0) return 0;
            if (x < 0) low = fmax(low, x / (x - y));
            if (y < 0) high = fmin(high, x / (x - y));
            if (low > high) return 0;
        }
    }
    return flat ? coplanar : boundary ? contact : 1;
}

// Depth-first node order plus a skip pointer avoids a fixed-depth device stack.
D U crossings(View target, const Segment &s, U edge, Hit *out, U capacity) {
    U count = 0, node = 0, end = target.nodes[0].skip;
    while (node < end) {
        const Node &box = target.nodes[node];
        if (!overlaps(s, box)) {
            node = box.skip;
            continue;
        }
        ++node;
        for (U k = 0; k < box.count; ++k) {
            U face = target.order[box.begin + k];
            uint3 tri = target.f[face];
            double t;
            U result = intersect(s, target.v[tri.x], target.v[tri.y], target.v[tri.z], t);
            if (!result) continue;
            if (result != 1) return result;
            if (out && count < capacity) out[count] = {edge, face, t};
            ++count;
        }
    }
    return count;
}

extern "C" __global__ void mesh_edges(View source, View target, U n, U *offsets, Hit *hits) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U capacity = hits ? offsets[i + 1] - offsets[i] : 0;
    if (hits && !capacity) return;
    uint4 e = source.edges[i];
    V a = source.v[e.x], b = source.v[e.y];
    U count = crossings(target, segment(a, b - a), i, hits ? hits + offsets[i] : nullptr, capacity);
    if (!hits) offsets[i] = count;
}

// Fixed retries keep results reproducible when an axis-aligned ray lands
// on a triangulation diagonal, shared edge, or vertex. Each end lies outside
// the root bounds because at least one direction component has magnitude 1.
__device__ __constant__ V directions[] = {
    {1, 0, 0},
    {1, .381966011250105, -.292893218813452},
    {-.618033988749895, 1, .414213562373095},
    {.267949192431123, -.732050807568877, 1},
    {-1, .577350269189626, .23606797749979},
    {.754877666246693, -1, -.324717957244746},
    {-.447213595499958, -.271828182845904, -1},
};
extern "C" __global__ void mesh_inside(View source, View target, U n, U *inside) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    V p = source.v[i], lo = target.nodes[0].lo, hi = target.nodes[0].hi;
    inside[i] = 0;
    if (p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y || p.z < lo.z || p.z > hi.z) return;
    double span = 2 * sizeOf(hi - lo);
    for (V dir : directions) {
        U count = crossings(target, segment(p, dir * span), 0, nullptr, 0);
        if (count < coplanar) {
            inside[i] = count & 1;
            return;
        }
    }
    inside[i] = contact;
}

// The first pass produces counts. Check parity before turning those counts
// into offsets. Endpoints must agree even when there are no crossings.
extern "C" __global__ void mesh_check_counts(View src, U ne, const U *counts, const U *inside,
                                             U *status) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    uint4 e = src.edges[i];
    U a = inside[e.x], b = inside[e.y], n = counts[i];
    if (n == coplanar)
        atomicMin(status, 1u);
    else if (n == contact)
        atomicMin(status, 2u);
    else if (a > 1 || b > 1)
        atomicMin(status, 3u);
    else if ((a ^ b) != (n & 1))
        atomicMin(status, 4u);
}

// One thread owns each independent edge run. Use insertion sort for short
// runs and gapped passes for edges that cross many separate shells.
extern "C" __global__ void mesh_order_hits(U ne, U nf, const U *offsets, Hit *hits, U *status) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    U n = offsets[i + 1] - offsets[i];
    if (!n) return;
    Hit *p = hits + offsets[i];
    for (U k = 0; k < n; ++k)
        if (p[k].edge != i || p[k].face >= nf || !(p[k].t > 0 && p[k].t < 1)) {
            atomicMin(status, 5u);
            return;
        }
    if (n == 1) return;
    U gap = 1;
    while (gap < n / 3)
        gap = 3 * gap + 1;
    for (; gap; gap /= 3) {
        for (U k = gap; k < n; ++k) {
            Hit h = p[k];
            U j = k;
            while (j >= gap && h.t < p[j - gap].t) {
                p[j] = p[j - gap];
                j -= gap;
            }
            p[j] = h;
        }
    }
    for (U k = 1; k < n; ++k)
        if (p[k].t - p[k - 1].t <= 0x1p-44) atomicMin(status, 6u);
}

#include "mesh_tree.cuh"
#include "mesh_build.cuh"
#include "mesh_validate.cuh"
