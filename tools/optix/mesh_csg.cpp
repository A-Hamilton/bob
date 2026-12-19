// Operation dispatch and ownership for general CUDA mesh Booleans.
#include "cuda_device.h"
#include "mesh_device.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace bob_mesh {
namespace {
// Download the indexed inputs only if a polygon needs the host triangulator.
Mesh download(const Operand &m) {
    using namespace bob_cuda;
    Mesh out;
    out.v.resize(m.nv);
    out.f.resize(m.nf);
    out.edges.resize(m.ne);
    CU(cuMemcpyDtoH(out.v.data(), m.v, m.nv * sizeof(Vec)));
    CU(cuMemcpyDtoH(out.f.data(), m.f, m.nf * sizeof(Tri)));
    CU(cuMemcpyDtoH(out.edges.data(), m.edges, m.ne * sizeof(Edge)));
    return out;
}

void solve(const double *left, U na, const double *right, U nb, const char *ptx, U size, U ordinal,
           U op, Mesh &out, Stats &s) {
    using namespace bob_cuda;
    if (!ptx || !size) throw std::invalid_argument("Missing mesh query PTX");
    auto start = Clock::now();
    Device d;
    d.init(ordinal, ptx, size, s);
    s.init_ms = elapsed(start);
    start = Clock::now();
    Operand operands[2] = {prepareDevice(d, left, na), prepareDevice(d, right, nb)};
    s.preparation_ms = elapsed(start);
    auto &a = operands[0], &b = operands[1];
    CUdeviceptr scale = 0, original = b.v;
    try {
        query(d, s, operands);
    } catch (const Contact &) {
        start = Clock::now();
        scale = d.alloc(sizeof(double));
        b.v = d.alloc(b.nv * sizeof(Vec));
        d.launch("mesh_contact_scale", threads, original, b.nv, scale);
        d.launch("mesh_shift", b.nv, original, b.nv, scale, b.v);
        s.retried = 1;
        s.preparation_ms += elapsed(start);
        query(d, s, operands);
        if (!s.crossings) throw Ambiguous("Tangent or coincident meshes");
    }

    start = Clock::now();
    Result mesh{};
    s.device_assembly = assembleDevice(d, operands, op, mesh);
    if (!s.device_assembly) {
        auto transfer = Clock::now();
        Query q;
        downloadQuery(operands, q);
        Mesh m = download(a), n = download(b), host;
        s.copy_ms += elapsed(transfer);
        assemble(m, n, q, op, host);
        if (host.f.empty()) throw Ambiguous("Empty Boolean result");
        size_t vb = host.v.size() * sizeof(Vec), fb = host.f.size() * sizeof(Tri);
        mesh = {d.alloc(vb), d.alloc(fb), U(host.v.size()), U(host.f.size()), 0};
        transfer = Clock::now();
        CU(cuMemcpyHtoD(mesh.verts, host.v.data(), vb));
        CU(cuMemcpyHtoD(mesh.faces, host.f.data(), fb));
        s.copy_ms += elapsed(transfer);
    }
    if (s.retried) {
        if (a.nv + b.nv + s.crossings != mesh.nv) throw Ambiguous("Invalid contact vertex count");
        b.v = original;
        CU(cuMemcpyDtoD(mesh.verts + a.nv * sizeof(Vec), original, b.nv * sizeof(Vec)));
        auto bad = d.alloc(sizeof(U));
        CU(cuMemsetD32(bad, 0, 1));
        auto p = mesh.verts + (a.nv + b.nv) * sizeof(Vec);
        if (a.nh) d.launch("mesh_restore", a.nh, a, b, scale, p, bad);
        if (b.nh) d.launch("mesh_restore", b.nh, b, a, scale, p + a.nh * sizeof(Vec), bad);
        U failed;
        CU(cuMemcpyDtoH(&failed, bad, sizeof failed));
        if (failed) throw Ambiguous("Unstable edge or triangle contact");
    }
    s.assembly_ms = elapsed(start) - s.copy_ms;
    s.large_loops = mesh.large_loops;
    start = Clock::now();
    validateDevice(d, mesh.verts, mesh.nv, mesh.faces, mesh.nf, out);
    s.validation_ms = elapsed(start);
}
} // namespace

#ifdef _WIN32
#define BOB_MESH_API extern "C" __declspec(dllexport)
#else
#define BOB_MESH_API extern "C"
#endif

// The caller owns the returned handle. Both views live until the matching
// free call, including when a downstream array copy raises an exception.
BOB_MESH_API void *bob_cuda_mesh_v3(const char *ptx, U size, const double *a, U na, const double *b,
                                    U nb, U op, U ordinal, const Vec **vertices, const Tri **faces,
                                    Stats *stats) {
    using bob_cuda::valid;
    if (!valid(stats)) return nullptr;
    *stats = {};
    try {
        if (!valid(a) || !valid(b) || !valid(vertices) || !valid(faces) || op > 2 || na < 4 ||
            nb < 4 || na > maxFaces || nb > maxFaces - na)
            throw std::invalid_argument("Invalid mesh Boolean arguments");
        auto result = std::make_unique<Mesh>();
        solve(a, na, b, nb, ptx, size, ordinal, op, *result, *stats);
        stats->nverts = U(result->v.size());
        stats->ntris = U(result->f.size());
        *vertices = result->v.data();
        *faces = result->f.data();
        return result.release();
    } catch (const std::exception &e) {
        std::snprintf(stats->error, sizeof stats->error, "%s", e.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof stats->error, "Mesh Boolean failed");
    }
    return nullptr;
}

BOB_MESH_API void bob_cuda_mesh_free_v1(void *p) { delete static_cast<Mesh *>(p); }

// Pack one batch without allocating expanded double-precision triangle,
// cross-product and length arrays. Each little-endian record is 50 bytes.
BOB_MESH_API int bob_mesh_stl_v1(const Vec *v, U nv, const Tri *f, U nf, unsigned char *out) {
    if (!bob_cuda::valid(v) || !bob_cuda::valid(f) || !out || nv > maxFaces || nf > maxFaces)
        return 1;
    for (U i = 0; i < nf; ++i) {
        Tri t = f[i];
        if (t[0] >= nv || t[1] >= nv || t[2] >= nv) return 1;
        Vec a = v[t[0]], b = v[t[1]], c = v[t[2]];
        Vec normal = (b - a).cross(c - a);
        double length = std::sqrt(normal.dot(normal));
        if (!(length > 0) || !std::isfinite(length)) return 1;
        Vec n = normal * (1 / length);
        float record[] = {float(n.x), float(n.y), float(n.z), float(a.x), float(a.y), float(a.z),
                          float(b.x), float(b.y), float(b.z), float(c.x), float(c.y), float(c.z)};
        std::memcpy(out, record, sizeof record);
        out[48] = out[49] = 0;
        out += 50;
    }
    return 0;
}
} // namespace bob_mesh
