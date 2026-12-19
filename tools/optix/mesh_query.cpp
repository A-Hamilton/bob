// Build stackless triangle BVHs and dispatch both directions of a Boolean query.
#include "cuda_device.h"
#include "mesh_csg.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace bob_mesh {
namespace {
using namespace bob_cuda;

// Device layouts in mesh_query.cu. A missed node jumps past its entire subtree.
struct Node {
    Vec lo, hi;
    U skip, begin, count, padding;
};
struct View {
    CUdeviceptr v, f, edges, order, nodes;
};
static_assert(sizeof(Node) == 64 && sizeof(View) == 40 && sizeof(Hit) == 16);
static_assert(sizeof(Vec) == 24 && sizeof(Tri) == 12 && sizeof(Edge) == 16);

struct Bounds {
    Vec lo, hi;
    void include(Vec v) {
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
    }
};

struct Tree {
    std::vector<Bounds> boxes;
    std::vector<U> order;
    std::vector<Node> nodes;

    explicit Tree(const Mesh &m) : boxes(m.f.size()), order(m.f.size()) {
        std::iota(order.begin(), order.end(), 0u);
        for (U i = 0; i < m.f.size(); ++i) {
            const Tri &f = m.f[i];
            for (U j : f.i)
                if (j >= m.v.size()) throw std::invalid_argument("Invalid triangle vertex");
            boxes[i] = {m.v[f[0]], m.v[f[0]]};
            boxes[i].include(m.v[f[1]]);
            boxes[i].include(m.v[f[2]]);
        }
        nodes.reserve(m.f.size());
        build(0, U(order.size()));
    }

    void build(U first, U last) {
        Bounds bounds = boxes[order[first]];
        for (U i = first + 1; i < last; ++i) {
            const auto &b = boxes[order[i]];
            bounds.include(b.lo);
            bounds.include(b.hi);
        }
        U slot = U(nodes.size());
        nodes.push_back({bounds.lo, bounds.hi, 0, first, 0, 0});
        if (last - first <= 4) {
            nodes[slot].count = last - first;
        } else {
            Vec extent = bounds.hi - bounds.lo;
            U axis = extent.x >= extent.y ? 0 : 1;
            if (extent.z > extent[axis]) axis = 2;
            auto center = [&](U i) { return boxes[i].lo[axis] + boxes[i].hi[axis]; };
            U mid = (first + last) / 2;
            std::nth_element(order.begin() + first, order.begin() + mid, order.begin() + last,
                             [&](U a, U b) {
                                 double x = center(a), y = center(b);
                                 return x == y ? a < b : x < y;
                             });
            build(first, mid);
            build(mid, last);
        }
        nodes[slot].skip = U(nodes.size());
    }
};

template <class T> CUdeviceptr upload(Device &d, const std::vector<T> &input) {
    size_t n = input.size() * sizeof(T);
    CUdeviceptr p = d.alloc(n);
    CU(cuMemcpyHtoD(p, input.data(), n));
    return p;
}

struct Work {
    View view;
    CUdeviceptr counts, inside, hits = 0;
    std::vector<U> offsets;

    void prepare(Device &d, const Mesh &m) {
        if (m.f.empty() || m.f.size() > maxFaces || m.v.empty() || m.v.size() > 3 * maxFaces ||
            m.edges.empty() || m.edges.size() > 3 * maxFaces)
            throw std::invalid_argument("Invalid CUDA mesh dimensions");
        for (const Vec &p : m.v)
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                throw std::invalid_argument("Nonfinite CUDA mesh position");
        for (const Edge &e : m.edges)
            if (e.a >= m.v.size() || e.b >= m.v.size() || e.a == e.b)
                throw std::invalid_argument("Invalid edge endpoints");
        Tree tree(m);
        view = {upload(d, m.v), upload(d, m.f), upload(d, m.edges), upload(d, tree.order),
                upload(d, tree.nodes)};
        offsets.resize(m.edges.size() + 1);
        counts = d.alloc(offsets.size() * sizeof(U));
        inside = d.alloc(m.v.size() * sizeof(U));
    }

    // Reserve a deterministic output interval per edge, without a global hit counter.
    void scan(Device &d, const Mesh &m, Side &side, U &total) {
        CU(cuMemcpyDtoH(offsets.data(), counts, m.edges.size() * sizeof(U)));
        side.inside.resize(m.v.size());
        CU(cuMemcpyDtoH(side.inside.data(), inside, m.v.size() * sizeof(U)));
        U sum = 0;
        for (U i = 0; i < m.edges.size(); ++i) {
            U count = offsets[i];
            if (count == ~1u) throw Ambiguous("Coplanar edge and face overlap");
            if (count == ~0u) throw Contact("Vertex, edge or tangent contact between meshes");
            if (count > maxHits - total - sum)
                throw std::length_error("Too many mesh intersections");
            offsets[i] = sum;
            sum += count;
        }
        offsets.back() = sum;
        for (U state : side.inside)
            if (state > 1) throw Ambiguous("Unresolved point-in-mesh ray parity");
        for (U i = 0; i < m.edges.size(); ++i) {
            const Edge &e = m.edges[i];
            if ((side.inside[e.a] ^ side.inside[e.b]) != ((offsets[i + 1] - offsets[i]) & 1))
                throw Ambiguous("Edge crossings disagree with endpoint classification");
        }
        total += sum;
        side.hits.resize(sum);
        if (!sum) return;
        CU(cuMemcpyHtoD(counts, offsets.data(), offsets.size() * sizeof(U)));
        hits = d.alloc(sum * sizeof(Hit));
        CU(cuMemsetD8(hits, 255, sum * sizeof(Hit)));
    }

    void finish(Side &side, size_t nfaces) const {
        if (!hits) return;
        CU(cuMemcpyDtoH(side.hits.data(), hits, side.hits.size() * sizeof(Hit)));
        for (U i = 0; i + 1 < offsets.size(); ++i) {
            auto first = side.hits.begin() + offsets[i], last = side.hits.begin() + offsets[i + 1];
            for (auto h = first; h != last; ++h)
                if (h->edge != i || h->face >= nfaces || !(h->t > 0 && h->t < 1))
                    throw Ambiguous("Invalid CUDA crossing record");
            if (last - first < 2) continue;
            std::sort(first, last, [](Hit a, Hit b) { return a.t < b.t; });
            for (auto h = first + 1; h != last; ++h)
                if (h->t - (h - 1)->t <= 0x1p-44)
                    throw Ambiguous("Coincident crossings on a mesh edge");
        }
    }
};
} // namespace

void query(const Mesh &a, const Mesh &b, const char *ptx, U ptSize, U ordinal, Query &out,
           Stats &stats) {
    if (!ptx || !ptSize) throw std::invalid_argument("Missing mesh query PTX");
    auto t = Clock::now();
    Device d;
    d.init(ordinal, ptx, ptSize, stats);
    const Mesh *input[] = {&a, &b};
    Work work[2];
    for (U i = 0; i < 2; ++i) work[i].prepare(d, *input[i]);
    stats.init_ms = elapsed(t);

    t = Clock::now();
    for (U i = 0; i < 2; ++i) {
        auto &w = work[i];
        auto other = work[1 - i].view;
        U ne = U(input[i]->edges.size()), nv = U(input[i]->v.size());
        d.launch("mesh_edges", ne, w.view, other, ne, w.counts, CUdeviceptr(0));
        d.launch("mesh_inside", nv, w.view, other, nv, w.inside);
    }
    CU(cuCtxSynchronize());
    stats.compute_ms = elapsed(t);
    t = Clock::now();
    stats.crossings = 0;
    for (U i = 0; i < 2; ++i) work[i].scan(d, *input[i], out.side[i], stats.crossings);
    stats.copy_ms = elapsed(t);
    if (!stats.crossings) return;

    t = Clock::now();
    for (U i = 0; i < 2; ++i) {
        auto &w = work[i];
        U n = U(input[i]->edges.size());
        if (w.hits) d.launch("mesh_edges", n, w.view, work[1 - i].view, n, w.counts, w.hits);
    }
    CU(cuCtxSynchronize());
    stats.compute_ms += elapsed(t);
    t = Clock::now();
    for (U i = 0; i < 2; ++i) work[i].finish(out.side[i], input[1 - i]->f.size());
    stats.copy_ms += elapsed(t);
}
} // namespace bob_mesh
