// Assemble oriented loops from edge crossings. One hit has one outgoing
// and one incoming segment in the first solid's winding. A face pair is
// their unique key. The same two hit vertices are shared by both meshes.
#pragma once
#include "mesh_fill.cuh"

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
        if (++length > mesh_fill::maxLoop) {
            complexLoop(j);
            return;
        }
    }
    if (length < 3) {
        error(j);
        return;
    }
    U face = arc.x;
    uint3 f = sourceFace(j, face);
    double area = 0;
    for (U k = next[first]; next[k] != first; k = next[k])
        area += mesh_fill::turn(j.verts, f, arc.y, j.arcs[k].y, j.arcs[next[k]].y);
    if (!isfinite(area) || area == 0) {
        complexLoop(j);
        return;
    }
    if (area > 0) {
        atomicAdd(&rings[face].outer, 1u);
        counts[i] = length - 2;
    } else {
        holes[first] = atomicExch(&rings[face].inner, first + 1);
        atomicAdd(&rings[face].length, length + 2);
    }
}

extern "C" __global__ void mesh_ring_sizes(Job j, const Rings *rings, U *counts) {
    U i = indexOfThread(), nf = j.a.nf + j.b.nf;
    if (i < nf && rings[i].inner && rings[i].outer != 1) complexLoop(j);
    if (i >= j.arcCount || !counts[nf + i]) return;
    Rings r = rings[j.arcs[i].x];
    if (r.inner) {
        counts[nf + i] += r.length;
        if (counts[nf + i] + 2 > mesh_fill::maxLoop) complexLoop(j);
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
    while (head) {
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
                                           uint3 *output, const Rings *rings, U *holes) {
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
    Rings r = rings[face];
    U outer = length - r.length;
    U k = i - nf;
    for (U n = 0; n < outer; ++n) {
        loop[n] = j.arcs[k].y;
        k = next[k];
    }
    if (r.inner && !bridgeHoles(j, f, next, holes, r.inner, loop, outer, length)) {
        complexLoop(j);
        return;
    }
    if (!mesh_fill::triangulate(j.verts, f, loop, length, out, reverse)) complexLoop(j);
}
} // namespace mesh_build
