// Build stackless triangle BVHs and dispatch both directions of a Boolean query.
#include "cuda_device.h"
#include "mesh_device.h"
#include <algorithm>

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

struct Work {
    View view;
    void prepare(Device &d, Operand &m) {
        static_assert(threads == 256);
        U n = m.nf, depth = 0;
        while ((4u << depth) < n)
            ++depth;
        const U leaves = 1u << depth;
        const U nb = blocks(m.nv), bins = 16 * blocks(n);
        auto words = [&](U size) { return d.alloc(size * sizeof(U)); };
        view = {m.v, m.f, m.edges, words(n), d.alloc((2 * leaves - 1) * sizeof(Node))};
        auto extent = d.alloc(2 * (nb + 1) * sizeof(Vec)), bounds = extent + 2 * nb * sizeof(Vec);
        d.launch("mesh_extent", m.nv, m.v, m.nv, extent, 1u);
        d.launch("mesh_extent", threads, extent, nb, bounds, 2u);
        auto keys = words(n), other = words(n), rank = words(n), hist = words(bins + 1);
        auto base = d.alloc((blocks(bins) + 1) * sizeof(unsigned long long));
        d.launch("mesh_keys", n, m.v, m.f, bounds, n, keys, view.order);
        // No host-side scan totals are needed. Each radix pass always
        // permutes exactly n input faces, with ties in original order.
        if (leaves > 1) {
            for (U shift = 0; shift < 30; shift += 4) {
                d.launch("mesh_digits", n, keys, view.order, n, shift, hist, rank);
                d.launch("mesh_local_scan", bins, hist, bins, base);
                d.launch("mesh_bases", threads, base, blocks(bins));
                d.launch("mesh_offsets", bins, hist, bins, base);
                d.launch("mesh_scatter", n, keys, view.order, n, shift, hist, rank, other);
                std::swap(view.order, other);
            }
        }
        for (U span = 1; span <= leaves; span *= 2) {
            d.launch("mesh_level", leaves / span, m.v, m.f, n, view.order, view.nodes, depth, span);
            if (depth) --depth;
        }
        for (auto ptr : {extent, keys, other, rank, hist, base})
            CU(cuMemFree(ptr));
        m.offsets = words(m.ne + 1);
        m.inside = words(m.nv);
        m.hits = 0;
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

void query(Device &d, Stats &stats, Operand *operands) {
    auto t = Clock::now();
    Work work[2];
    for (U i = 0; i < 2; ++i)
        work[i].prepare(d, operands[i]);
    auto status = d.alloc(sizeof(U));
    CU(cuMemsetD32(status, ~0u, 1));
    stats.preparation_ms += elapsed(t);

    t = Clock::now();
    for (U i = 0; i < 2; ++i) {
        auto &m = operands[i];
        auto v = work[i].view, other = work[1 - i].view;
        d.launch("mesh_edges", m.ne, v, other, m.ne, m.offsets, CUdeviceptr(0));
        d.launch("mesh_inside", m.nv, v, other, m.nv, m.inside);
        d.launch("mesh_check_counts", m.ne, v, m.ne, m.offsets, m.inside, status);
    }
    try {
        checkQuery(status);
    } catch (const Contact &) {
        // A displaced retry will build fresh views and classifications.
        for (U i = 0; i < 2; ++i) {
            CU(cuMemFree(work[i].view.order));
            CU(cuMemFree(work[i].view.nodes));
            CU(cuMemFree(operands[i].offsets));
            CU(cuMemFree(operands[i].inside));
        }
        CU(cuMemFree(status));
        stats.compute_ms += elapsed(t);
        throw;
    }
    stats.crossings = 0;
    for (U i = 0; i < 2; ++i) {
        auto &m = operands[i];
        m.nh = scanDevice(d, m.offsets, m.ne);
        if (m.nh > maxHits - stats.crossings)
            throw std::length_error("Too many mesh intersections");
        stats.crossings += m.nh;
        if (!m.nh) continue;
        m.hits = d.alloc(m.nh * sizeof(Hit));
        CU(cuMemsetD8(m.hits, 255, m.nh * sizeof(Hit)));
        d.launch("mesh_edges", m.ne, work[i].view, work[1 - i].view, m.ne, m.offsets, m.hits);
        d.launch("mesh_order_hits", m.ne, m.ne, operands[1 - i].nf, m.offsets, m.hits, status);
    }
    checkQuery(status);
    for (const auto &w : work) {
        CU(cuMemFree(w.view.order));
        CU(cuMemFree(w.view.nodes));
    }
    stats.compute_ms += elapsed(t);
}

// Only the exceptional CPU polygon path needs host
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
