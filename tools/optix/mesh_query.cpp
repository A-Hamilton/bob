// Build stackless triangle BVHs and dispatch both directions of a Boolean query.
#include "cuda_device.h"
#include "mesh_device.h"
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
        counts = d.alloc((m.edges.size() + 1) * sizeof(U));
        inside = d.alloc(m.v.size() * sizeof(U));
    }
};

void checkQuery(CUdeviceptr status) {
    U error;
    CU(cuMemcpyDtoH(&error, status, sizeof error));
    switch (error) {
    case ~0u:
        return;
    case 1:
        throw Ambiguous("Coplanar edge and face overlap");
    case 2:
        throw Contact("Vertex, edge or tangent contact between meshes");
    case 3:
        throw Ambiguous("Unresolved point-in-mesh ray parity");
    case 4:
        throw Ambiguous("Edge crossings disagree with endpoint classification");
    case 5:
        throw Ambiguous("Invalid CUDA crossing record");
    default:
        throw Ambiguous("Coincident crossings on a mesh edge");
    }
}
} // namespace

void query(Device &d, const Mesh &a, const Mesh &b, Stats &stats, Operand *operands) {
    auto t = Clock::now();
    const Mesh *input[] = {&a, &b};
    Work work[2];
    for (U i = 0; i < 2; ++i)
        work[i].prepare(d, *input[i]);
    auto status = d.alloc(sizeof(U));
    CU(cuMemsetD32(status, ~0u, 1));
    stats.init_ms += elapsed(t);

    t = Clock::now();
    for (U i = 0; i < 2; ++i) {
        auto &w = work[i];
        auto other = work[1 - i].view;
        U ne = U(input[i]->edges.size()), nv = U(input[i]->v.size());
        d.launch("mesh_edges", ne, w.view, other, ne, w.counts, CUdeviceptr(0));
        d.launch("mesh_inside", nv, w.view, other, nv, w.inside);
        d.launch("mesh_check_counts", ne, w.view, ne, w.counts, w.inside, status);
    }
    checkQuery(status);
    stats.crossings = 0;
    for (U i = 0; i < 2; ++i) {
        auto &w = work[i];
        const auto &m = *input[i];
        U ne = U(m.edges.size()), nh = scanDevice(d, w.counts, ne);
        if (nh > maxHits - stats.crossings) throw std::length_error("Too many mesh intersections");
        stats.crossings += nh;
        if (nh) {
            w.hits = d.alloc(nh * sizeof(Hit));
            CU(cuMemsetD8(w.hits, 255, nh * sizeof(Hit)));
        }
        operands[i] = {w.view.v, w.view.f,      w.view.edges,  w.counts, w.inside,
                       w.hits,   U(m.v.size()), U(m.f.size()), ne,       nh};
    }
    for (U i = 0; i < 2; ++i) {
        auto &w = work[i];
        U n = operands[i].ne;
        if (!w.hits) continue;
        d.launch("mesh_edges", n, w.view, work[1 - i].view, n, w.counts, w.hits);
        d.launch("mesh_order_hits", n, n, operands[1 - i].nf, w.counts, w.hits, status);
    }
    checkQuery(status);
    stats.compute_ms += elapsed(t);
}

// Only the exceptional CPU polygon path and the contact retry need host
// records. Normally all hits stay on the device through validation.
void downloadQuery(const Operand *operands, Query &out) {
    for (U i = 0; i < 2; ++i) {
        auto &s = out.side[i];
        const auto &m = operands[i];
        s.inside.resize(m.nv);
        CU(cuMemcpyDtoH(s.inside.data(), m.inside, m.nv * sizeof(U)));
        s.hits.resize(m.nh);
        if (m.nh) CU(cuMemcpyDtoH(s.hits.data(), m.hits, m.nh * sizeof(Hit)));
    }
}
} // namespace bob_mesh
