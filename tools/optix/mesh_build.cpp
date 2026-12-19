// GPU loop assembly. Reuse the uploaded operands, classifications and sorted
// crossings from mesh_query. Only scalar sizes and status leave the device.
#include "mesh_device.h"

namespace bob_mesh {
namespace {
using namespace bob_cuda;
struct Job {
    Operand a, b;
    CUdeviceptr verts, pairs, arcs, cut, status;
    U op, arcCount;
};
static_assert(sizeof(Operand) == 64 && sizeof(Job) == 176);

bool finished(CUdeviceptr status) {
    U code;
    CU(cuMemcpyDtoH(&code, status, sizeof code));
    if (code & 1) throw Ambiguous("Invalid Boolean face connectivity");
    return code == 0;
}
} // namespace

bool assembleDevice(Device &d, const Operand *inputs, U op, Result &out) {
    const auto &a = inputs[0], &b = inputs[1];
    U nh = a.nh + b.nh, ne = a.ne + b.ne, nf = a.nf + b.nf;
    U arcs = nh ? 2 * (ne + 2 * nh) : 0;
    U entries = nf + arcs;
    auto words = [&](U count) { return d.alloc(count * sizeof(U)); };
    out.nv = a.nv + b.nv + nh;
    out.verts = d.alloc(out.nv * sizeof(Vec));
    CU(cuMemcpyDtoD(out.verts, a.v, a.nv * sizeof(Vec)));
    CU(cuMemcpyDtoD(out.verts + a.nv * sizeof(Vec), b.v, b.nv * sizeof(Vec)));

    Job job{a, b, out.verts, 0, 0, words(nf), words(1), op, arcs};
    CU(cuMemsetD32(job.cut, 0, nf));
    CU(cuMemsetD32(job.status, 0, 1));
    CUdeviceptr next = 0, holes = 0;
    if (nh) {
        U size = 8;
        while (size < 2 * arcs)
            size <<= 1;
        auto map = words(size);
        next = words(arcs);
        job.pairs = words(4 * nh);
        job.arcs = words(4 * arcs);
        CU(cuMemsetD32(job.arcs, ~0u, 4 * arcs));
        CU(cuMemsetD32(map, ~0u, size));
        d.launch("mesh_endpoints", nh, job);
        d.launch("mesh_index_pairs", nh, job, map, size - 1);
        d.launch("mesh_pair_arcs", nh, job, map, size - 1);
        d.launch("mesh_edge_arcs", ne, job);

        CU(cuMemsetD32(map, ~0u, size));
        auto claimed = words(arcs);
        CU(cuMemsetD32(claimed, 0, arcs));
        d.launch("mesh_index_arcs", arcs, job, map, size - 1);
        d.launch("mesh_link_arcs", arcs, job, map, size - 1, next, claimed);
        finished(job.status);
        CU(cuMemFree(map));
        holes = claimed; // Reuse predecessor storage for linked hole lists.
        CU(cuMemFree(job.pairs));
    }
    auto counts = words(entries + 1);
    CUdeviceptr rings = 0;
    if (nh) {
        rings = words(3 * nf);
        CU(cuMemsetD32(rings, 0, 3 * nf));
    }
    d.launch("mesh_loop_counts", entries, job, next, counts, rings, holes);
    if (nh) d.launch("mesh_ring_sizes", nf, job, next, rings, holes, counts);
    out.nf = scanDevice(d, counts, entries);
    if (!finished(job.status)) return false;
    if (!out.nf) throw Ambiguous("Empty Boolean result");
    if (out.nf > maxFaces) throw std::length_error("Boolean result exceeds face limit");
    out.faces = d.alloc(out.nf * sizeof(Tri));
    auto scratch = nh ? words(3 * out.nf) : CUdeviceptr(0);
    // Each entry in the queue owns at least 1025 - 2 output triangles.
    auto large = nh ? words(1 + out.nf / 1023) : CUdeviceptr(0);
    if (nh) CU(cuMemsetD32(large, 0, 1));
    d.launch("mesh_emit_loops", entries, job, next, counts, scratch, out.faces, rings, holes,
             large);
    if (nh) {
        CU(cuMemcpyDtoH(&out.large_loops, large, sizeof(U)));
        if (out.large_loops)
            d.launchBlocks("mesh_emit_large", out.large_loops, 128, job, counts, scratch, out.faces,
                           large);
        CU(cuMemFree(large));
    }
    bool ok = finished(job.status);
    if (nh) {
        CU(cuMemFree(scratch));
        CU(cuMemFree(next));
        CU(cuMemFree(job.arcs));
        CU(cuMemFree(rings));
        CU(cuMemFree(holes));
    }
    CU(cuMemFree(counts));
    return ok;
}
} // namespace bob_mesh
