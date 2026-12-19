// Launch the device-side weld, deterministic compaction and topology checks.
#include "mesh_device.h"
#include <algorithm>
#include <limits>

namespace bob_mesh {
namespace {
using namespace bob_cuda;
using Count = unsigned long long;
static_assert(threads == 256 && sizeof(Vec) == 24 && sizeof(Tri) == 12);

Count scanBlocks(Device &d, CUdeviceptr base, U n) {
    d.launch("mesh_bases", threads, base, n);
    Count total;
    CU(cuMemcpyDtoH(&total, base + n * sizeof(Count), sizeof total));
    return total;
}

void checkStatus(CUdeviceptr status) {
    U code;
    CU(cuMemcpyDtoH(&code, status, sizeof code));
    switch (code) {
    case ~0u:
        return;
    case 1:
        throw Ambiguous("Invalid output vertex");
    case 2:
        throw Ambiguous("Triangle flipped or collapsed at mesh precision");
    case 3:
        throw Ambiguous("Expected an outward facing solid with positive volume");
    case 4:
        throw Ambiguous("Non-manifold or misoriented edge");
    case 5:
        throw Ambiguous("Open edge or non-manifold mesh vertex");
    default:
        throw Ambiguous("Unknown mesh validation error");
    }
}
} // namespace

// counts holds n entries plus a sentinel. Return the sum and leave the
// complete range boundaries [0, ..., total] on the GPU.
U scanDevice(Device &d, CUdeviceptr counts, U n) {
    if (!n) {
        CU(cuMemsetD32(counts, 0, 1));
        return 0;
    }
    if (n > std::numeric_limits<U>::max() - threads) throw std::length_error("Scan too large");
    CUdeviceptr base = d.alloc((blocks(n) + 1) * sizeof(Count));
    d.launch("mesh_local_scan", n, counts, n, base);
    Count total = scanBlocks(d, base, blocks(n));
    if (total > std::numeric_limits<U>::max()) throw std::length_error("Mesh prefix overflow");
    d.launch("mesh_offsets", n, counts, n, base);
    return U(total);
}

void validateDevice(Device &d, CUdeviceptr verts, U nv, CUdeviceptr faces, U nf, Mesh &out) {
    if (!nf) throw Ambiguous("Empty Boolean result");
    if (!nv || nf > maxFaces || nv > maxFaces + maxHits || !verts || !faces)
        throw Ambiguous("Invalid CUDA result dimensions");

    // Use the larger of the two hash tables. Four slots per face bounds
    // the load below 75% even if no edge has a matching partner.
    U size = 8;
    while (size < std::max(2 * nv, 4 * nf))
        size <<= 1;
    auto words = [&](U n) { return d.alloc(n * sizeof(U)); };
    CUdeviceptr table = words(size), reps = words(3 * nf), first = words(nv), error = words(1);
    CU(cuMemsetD32(table, ~0u, size));
    CU(cuMemsetD32(first, ~0u, nv));
    CU(cuMemsetD32(error, ~0u, 1));
    d.launch("mesh_weld", 3 * nf, verts, nv, faces, 3 * nf, table, size - 1, reps, first, error);
    checkStatus(error);

    U nb = blocks(nf);
    CUdeviceptr rank = d.alloc(nf * sizeof(Count)), base = d.alloc((nb + 1) * sizeof(Count));
    d.launch("mesh_ranks", nf, reps, first, nf, rank, base);
    Count total = scanBlocks(d, base, nb);
    U count = U(total), triangles = U(total >> 32);
    if (!triangles) throw Ambiguous("Empty Boolean result");
    if (count < 4 || count > nv || count > triangles || triangles > nf)
        throw Ambiguous("Expected a closed triangular solid");
    CUdeviceptr remap = words(nv), v = d.alloc(count * sizeof(Vec)),
                f = d.alloc(triangles * sizeof(Tri));
    CUdeviceptr volumes = d.alloc(nb * sizeof(double));
    d.launch("mesh_vertices", nf, verts, faces, reps, first, nf, rank, base, remap, v);
    d.launch("mesh_triangles", nf, verts, faces, reps, remap, nf, rank, base, v, f, volumes, error);
    d.launch("mesh_volume", threads, volumes, nb, error);

    // After compaction the corner and vertex scratch arrays are free.
    CUdeviceptr twin = reps, head = first, degree = remap;
    CU(cuMemsetD32(table, ~0u, size));
    CU(cuMemsetD32(twin, ~0u, 3 * triangles));
    CU(cuMemsetD32(degree, 0, count));
    d.launch("mesh_pair_edges", 3 * triangles, f, 3 * triangles, table, size - 1, twin, head,
             degree, error);
    d.launch("mesh_fans", count, twin, head, degree, count, error);
    checkStatus(error);

    out.v.resize(count);
    out.f.resize(triangles);
    out.edges.clear();
    CU(cuMemcpyDtoH(out.v.data(), v, count * sizeof(Vec)));
    CU(cuMemcpyDtoH(out.f.data(), f, triangles * sizeof(Tri)));
}
} // namespace bob_mesh
