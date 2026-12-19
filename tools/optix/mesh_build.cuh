// Assemble oriented loops from edge crossings. One hit has one outgoing
// and one incoming segment in the first solid's winding. A face pair is
// their unique key. The same two hit vertices are shared by both meshes.
#pragma once
#include "mesh_large.cuh"

namespace mesh_build {
constexpr U none = ~0u;
struct Operand {
    const V *v;
    const uint3 *f;
    const uint4 *edges;
    const U *offsets, *inside;
    const Hit *hits;
    U nv, nf, ne, nh;
};
struct Job {
    Operand a, b;
    V *verts;
    uint4 *pairs, *arcs;
    U *cut, *status;
    U op, arcCount;
};
static_assert(sizeof(Operand) == 64 && sizeof(Job) == 176);

D U indexOfThread() { return blockIdx.x * blockDim.x + threadIdx.x; }
D U bucket(U face, U vertex, U mask) {
    U k = face * 0x9e3779b1u + vertex;
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    return k & mask;
}
D bool keep(Operand side, bool second, U v, U op) {
    return side.inside[v] == U(second ? op != 0 : op == 2);
}
D void error(Job j) { atomicOr(j.status, 1u); }
D void complexLoop(Job j) { atomicOr(j.status, 2u); }

// A tie retry uses the same small deterministic displacement for every point
// of the second solid. Only the connectivity can depend on the displaced mesh.
extern "C" __global__ void mesh_contact_scale(const V *v, U n, double *scale) {
    __shared__ double span[256];
    U lane = threadIdx.x;
    double x = 0;
    for (U i = lane; i < n; i += blockDim.x)
        x = fmax(x, sizeOf(v[i] - v[0]));
    span[lane] = x;
    __syncthreads();
    for (U step = 128; step; step /= 2) {
        if (lane < step) span[lane] = fmax(span[lane], span[lane + step]);
        __syncthreads();
    }
    if (!lane) *scale = span[0];
}
extern "C" __global__ void mesh_shift(const V *src, U n, const double *scale, V *out) {
    U i = indexOfThread();
    if (i < n) out[i] = src[i] + make_double3(.374723, -.761957, .928241) * (0x1p-34 * *scale);
}

// Recompute every contact from the original coordinates. Reject unstable
// hits outside the edge or triangle instead of using displaced coordinates.
extern "C" __global__ void mesh_restore(Operand src, Operand dst, const double *scale, V *out,
                                        U *bad) {
    U i = indexOfThread();
    if (i >= src.nh) return;
    Hit h = src.hits[i];
    uint4 e = src.edges[h.edge];
    uint3 f = dst.f[h.face];
    V a = src.v[e.x], b = src.v[e.y], d = b - a;
    V x = dst.v[f.x], y = dst.v[f.y], z = dst.v[f.z];
    V n = cross(y - x, z - x);
    double eps = 0x1p-41 * *scale;
    double denom = dot(n, d);
    if (fabs(denom) <= sizeOf(n) * eps) {
        atomicExch(bad, 1u);
        return;
    }
    double t = dot(n, x - a) / denom;
    if (fabs(t - h.t) > 1e-5 || t < -1e-11 || t > 1 + 1e-11) {
        atomicExch(bad, 1u);
        return;
    }
    V p = a + d * fmax(0., fmin(t, 1.));
    V corner[] = {x, y, z};
#pragma unroll
    for (U k = 0; k < 3; ++k) {
        V edge = corner[(k + 1) % 3] - corner[k];
        if (dot(cross(edge, p - corner[k]), n) < -eps * sizeOf(n) * sizeOf(edge)) {
            atomicExch(bad, 1u);
            return;
        }
    }
    if (sizeOf(p - a) <= eps)
        out[i] = a;
    else if (sizeOf(p - b) <= eps)
        out[i] = b;
    else if (sizeOf(p - x) <= eps)
        out[i] = x;
    else if (sizeOf(p - y) <= eps)
        out[i] = y;
    else if (sizeOf(p - z) <= eps)
        out[i] = z;
    else
        out[i] = make_double3(fabs(p.x) < eps ? 0 : p.x, fabs(p.y) < eps ? 0 : p.y,
                              fabs(p.z) < eps ? 0 : p.z);
}

extern "C" __global__ void mesh_endpoints(Job j) {
    U id = indexOfThread();
    if (id >= j.a.nh + j.b.nh) return;
    bool second = id >= j.a.nh;
    Operand side = second ? j.b : j.a;
    U i = second ? id - j.a.nh : id;
    Hit h = side.hits[i];
    uint4 e = side.edges[h.edge];
    V a = side.v[e.x], b = side.v[e.y];
    j.verts[j.a.nv + j.b.nv + id] = a + (b - a) * h.t;
    bool active = keep(side, second, e.x, j.op) ^ ((i - side.offsets[h.edge]) & 1u);
    bool left = second ? active == (j.op == 1) : active;
    U out = left ? e.z : e.w, in = left ? e.w : e.z;
    j.pairs[id] =
        second ? make_uint4(h.face, out, h.face, in) : make_uint4(out, h.face, in, h.face);
}

// Index the outgoing endpoint. Empty slots are distinct from every valid
// index. A repeated key is invalid even if it has a different vertex.
extern "C" __global__ void mesh_index_pairs(Job j, U *map, U mask) {
    U i = indexOfThread();
    if (i >= j.a.nh + j.b.nh) return;
    uint4 key = j.pairs[i];
    U k = bucket(key.x, key.y, mask);
    for (;; k = (k + 1) & mask) {
        U old = atomicCAS(map + k, none, i);
        if (old == none) return;
        uint4 p = j.pairs[old];
        if (p.x == key.x && p.y == key.y) {
            error(j);
            return;
        }
    }
}

extern "C" __global__ void mesh_pair_arcs(Job j, const U *map, U mask) {
    U i = indexOfThread();
    if (i >= j.a.nh + j.b.nh) return;
    uint4 key = j.pairs[i];
    U a = key.z, b = key.w;
    for (U k = bucket(a, b, mask);; k = (k + 1) & mask) {
        U id = map[k];
        if (id == none) {
            error(j);
            return;
        }
        uint4 p = j.pairs[id];
        if (p.x != a || p.y != b) continue;
        uint4 *arc = j.arcs + 2 * id;
        if (id == i || atomicCAS(&arc->x, none, a) != none) {
            error(j);
            return;
        }
        U base = j.a.nv + j.b.nv;
        arc->y = base + id;
        arc->z = base + i;
        arc->w = b;
        U from = j.op == 1 ? id : i, to = j.op == 1 ? i : id;
        arc[1] = make_uint4(j.a.nf + b, base + from, base + to, a);
        atomicExch(j.cut + a, 1u);
        atomicExch(j.cut + j.a.nf + b, 1u);
        return;
    }
}

// Each input edge owns one slot per interval, plus the reverse on the
// adjacent face. The priority in .w reproduces the CPU's loop start even
// when many threads visit the same source face in different orders.
extern "C" __global__ void mesh_edge_arcs(Job j) {
    U id = indexOfThread();
    if (id >= j.a.ne + j.b.ne) return;
    bool second = id >= j.a.ne;
    Operand s = second ? j.b : j.a;
    U edge = second ? id - j.a.ne : id;
    uint4 e = s.edges[edge];
    U vo = second ? j.a.nv : 0, fo = second ? j.a.nf : 0, ho = second ? j.a.nh : 0;
    U left = fo + e.z, right = fo + e.w;
    if (!j.cut[left] && !j.cut[right]) return;
    U prev = vo + e.x;
    bool active = keep(s, second, e.x, j.op);
    U end = s.offsets[edge + 1];
    for (U i = s.offsets[edge]; i <= end; ++i) {
        U next = i == end ? vo + e.y : j.a.nv + j.b.nv + ho + i;
        if (active) {
            U interval = id + ho + i;
            U slot = 2 * (j.a.nh + j.b.nh + interval);
            U rank = 0x80000000u | interval;
            if (j.cut[left]) j.arcs[slot] = make_uint4(left, prev, next, rank);
            if (j.cut[right]) j.arcs[slot + 1] = make_uint4(right, next, prev, rank);
        }
        active = !active;
        prev = next;
    }
}

// Indexing by (face, start) keeps repetitions of one vertex on other
// faces separate. Each arc must also have a unique predecessor.
extern "C" __global__ void mesh_index_arcs(Job j, U *map, U mask) {
    U i = indexOfThread();
    if (i >= j.arcCount) return;
    uint4 key = j.arcs[i];
    if (key.x == none) return;
    U k = bucket(key.x, key.y, mask);
    for (;; k = (k + 1) & mask) {
        U old = atomicCAS(map + k, none, i);
        if (old == none) return;
        uint4 p = j.arcs[old];
        if (p.x == key.x && p.y == key.y) {
            error(j);
            return;
        }
    }
}

extern "C" __global__ void mesh_link_arcs(Job j, const U *map, U mask, U *next, U *claimed) {
    U i = indexOfThread();
    if (i >= j.arcCount) return;
    uint4 a = j.arcs[i];
    if (a.x == none) return;
    for (U k = bucket(a.x, a.z, mask);; k = (k + 1) & mask) {
        U id = map[k];
        if (id == none) {
            error(j);
            return;
        }
        uint4 p = j.arcs[id];
        if (p.x != a.x || p.y != a.z) continue;
        if (atomicExch(claimed + id, 1u)) error(j);
        next[i] = id;
        return;
    }
}

// One source triangle can split into several positive loops. A negative
// loop is a hole and needs a shared bridge before ear clipping.
struct Rings {
    U outer, inner, length;
};
D uint3 sourceFace(Job j, U face) {
    if (face < j.a.nf) return j.a.f[face];
    uint3 f = j.b.f[face - j.a.nf];
    return make_uint3(f.x + j.a.nv, f.y + j.a.nv, f.z + j.a.nv);
}
extern "C" __global__ void mesh_loop_counts(Job j, const U *next, U *counts, Rings *rings,
                                            U *holes) {
    U i = indexOfThread(), nf = j.a.nf + j.b.nf;
    if (i >= nf + j.arcCount) return;
    counts[i] = 0;
    if (i < nf) {
        bool second = i >= j.a.nf;
        Operand s = second ? j.b : j.a;
        if (!j.cut[i]) counts[i] = keep(s, second, s.f[second ? i - j.a.nf : i].x, j.op);
        return;
    }
    U first = i - nf;
    uint4 arc = j.arcs[first];
    if (arc.x == none) return;
    U length = 1;
    for (U k = next[first]; k != first; k = next[k]) {
        if (j.arcs[k].w > arc.w) return;
        if (++length > mesh_fill::maxLargeLoop) {
            complexLoop(j);
            return;
        }
    }
    if (length < 3) {
        error(j);
        return;
    }
    U face = arc.x;
    mesh_fill::Plane plane{};
    plane.v = j.verts;
    if (!plane.setup(sourceFace(j, face))) {
        complexLoop(j);
        return;
    }
    double area = 0;
    double2 origin = plane.point(arc.y);
    for (U k = next[first]; next[k] != first; k = next[k])
        area += plane.turn(origin, plane.point(j.arcs[k].y), plane.point(j.arcs[next[k]].y));
    if (!isfinite(area) || area == 0) {
        complexLoop(j);
        return;
    }
    if (area > 0) {
        holes[first] = atomicExch(&rings[face].outer, first + 1);
        counts[i] = length - 2;
    } else {
        holes[first] = atomicExch(&rings[face].inner, first + 1);
        atomicAdd(&rings[face].length, length + 2);
    }
}

// A face with multiple disconnected shells can also have internal holes.
// Give each hole to the smallest enclosing shell. After link construction
// and leader election, arc.z/w are free to hold that shell's private hole
// list and extra corner count. Only one thread writes each face.
__device__ bool assignHoles(Job j, uint3 face, const U *next, U *links, Rings r) {
    mesh_fill::Plane plane{};
    plane.v = j.verts;
    if (!plane.setup(face)) return false;
    U work = 0;
    constexpr U budget = 1u << 17;
    for (U shell = r.outer; shell; shell = links[shell - 1]) {
        if (++work > budget) return false;
        uint4 &a = j.arcs[shell - 1];
        a.z = a.w = 0;
    }
    for (U hole = r.inner; hole;) {
        U h = hole - 1, k = h, length = 0;
        double2 q = plane.point(j.arcs[h].y);
        do {
            if (++work > budget) return false;
            double2 p = plane.point(j.arcs[k].y);
            if (p.x > q.x) q = p;
            ++length;
            k = next[k];
        } while (k != h);
        U owner = none;
        double smallest = 0;
        for (U shell = r.outer; shell; shell = links[shell - 1]) {
            U first = shell - 1;
            k = first;
            double2 origin = plane.point(j.arcs[k].y), a = origin;
            double area = 0;
            bool inside = false;
            do {
                if (++work > budget) return false;
                k = next[k];
                double2 b = plane.point(j.arcs[k].y);
                area += plane.turn(origin, a, b);
                if ((a.y > q.y) != (b.y > q.y) && (plane.turn(a, b, q) > 0) == (b.y > a.y))
                    inside = !inside;
                a = b;
            } while (k != first);
            if (inside && (owner == none || area < smallest)) {
                owner = first;
                smallest = area;
            }
        }
        if (owner == none) return false;
        uint4 &a = j.arcs[owner];
        U following = links[h];
        links[h] = a.z;
        a.z = hole;
        a.w += length + 2;
        hole = following;
    }
    return true;
}

extern "C" __global__ void mesh_ring_sizes(Job j, const U *next, const Rings *rings, U *links,
                                           U *counts) {
    U face = indexOfThread(), nf = j.a.nf + j.b.nf;
    if (face >= nf || !rings[face].inner) return;
    Rings r = rings[face];
    if (!r.outer) {
        complexLoop(j);
        return;
    }
    if (!links[r.outer - 1]) {
        j.arcs[r.outer - 1].z = r.inner;
        j.arcs[r.outer - 1].w = r.length;
    } else if (!assignHoles(j, sourceFace(j, face), next, links, r)) {
        complexLoop(j);
        return;
    }
    for (U shell = r.outer; shell; shell = links[shell - 1]) {
        U first = shell - 1;
        counts[nf + first] += j.arcs[first].w;
        if (counts[nf + first] + 2 > mesh_fill::maxLargeLoop) complexLoop(j);
    }
}

// The rightmost remaining hole always bridges toward the right. Only the
// outer loop owns this list. Geometric ordering makes atomic insertion order
// irrelevant, even for holes with the same rightmost coordinate.
__device__ bool bridgeHoles(Job j, uint3 face, const U *next, U *holes, U head, U *loop, U outer,
                            U length) {
    mesh_fill::Plane plane{};
    plane.v = j.verts;
    if (!plane.setup(face)) return false;
    U bridges = 0;
    while (head) {
        if (++bridges > 128) return false;
        U *best = &head;
        double xmax = -1.0e300;
        for (U *it = &head; *it; it = holes + (*it - 1)) {
            U first = *it - 1, k = first;
            do {
                double x = plane.point(j.arcs[k].y).x;
                if (x > xmax || (x == xmax && *it < *best)) {
                    xmax = x;
                    best = it;
                }
                k = next[k];
            } while (k != first);
        }
        U first = *best - 1, k = first, n = 0;
        *best = holes[first];
        do {
            if (outer + n + 2 >= length) return false;
            loop[outer + n++] = j.arcs[k].y;
            k = next[k];
        } while (k != first);
        if (!mesh_fill::bridge(j.verts, face, loop, outer, n)) return false;
        outer += n + 2;
    }
    return outer == length;
}

extern "C" __global__ void mesh_emit_loops(Job j, const U *next, const U *offset, U *scratch,
                                           uint3 *output, const Rings *rings, U *holes, U *large) {
    U i = indexOfThread(), nf = j.a.nf + j.b.nf;
    if (i >= nf + j.arcCount || offset[i] == offset[i + 1]) return;
    U face = i < nf ? i : j.arcs[i - nf].x;
    bool second = face >= j.a.nf, reverse = second && j.op == 1;
    uint3 f = sourceFace(j, face);
    uint3 *out = output + offset[i];
    if (i < nf) {
        *out = reverse ? make_uint3(f.x, f.z, f.y) : f;
        return;
    }
    // n+2 <= 3*n, so a loop's temporary ring fits in this private span.
    U *loop = scratch + 3 * offset[i];
    U length = offset[i + 1] - offset[i] + 2;
    U k = i - nf;
    U head = rings[face].inner ? j.arcs[k].z : 0;
    U outer = head ? length - j.arcs[k].w : length;
    for (U n = 0; n < outer; ++n) {
        loop[n] = j.arcs[k].y;
        k = next[k];
    }
    if (head && !bridgeHoles(j, f, next, holes, head, loop, outer, length)) {
        complexLoop(j);
        return;
    }
    static_assert(mesh_fill::maxLoop == 1024, "Update the queue capacity in assembleDevice");
    if (length > mesh_fill::maxLoop) {
        large[1 + atomicAdd(large, 1u)] = i;
        return;
    }
    if (!mesh_fill::triangulate(j.verts, f, loop, length, out, reverse)) complexLoop(j);
}

extern "C" __global__ void mesh_emit_large(Job j, const U *offset, U *scratch, uint3 *output,
                                           const U *large) {
    U i = large[blockIdx.x + 1];
    U face = j.arcs[i - j.a.nf - j.b.nf].x;
    U length = offset[i + 1] - offset[i] + 2;
    bool reverse = face >= j.a.nf && j.op == 1;
    bool ok = mesh_fill::triangulateLarge(j.verts, sourceFace(j, face), scratch + 3 * offset[i],
                                          length, output + offset[i], reverse);
    if (!ok && !threadIdx.x) complexLoop(j);
}
} // namespace mesh_build
