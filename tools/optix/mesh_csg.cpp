// Host-side topology and ownership for general CUDA mesh Booleans.
#include "cuda_device.h"
#include "mesh_device.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace bob_mesh {
namespace {
constexpr U none = ~0u;

// Buckets store indices into packed arrays, avoiding a heap allocation per
// GLB vertex or directed edge. All collisions are checked against the full key.
struct Index {
    std::vector<U> slots;
    U mask;
    explicit Index(U n) {
        U size = 8;
        while (size < 2 * n)
            size <<= 1;
        slots.assign(size, none);
        mask = size - 1;
    }
    U bucket(uint64_t x) const {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        return U(x ^ (x >> 32)) & mask;
    }
};

uint64_t bits(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof u);
    return x == 0 ? 0 : u;
}

// A closed, triangulated manifold has at most one vertex per face (the
// tetrahedron is the tight case). Reject malformed streams before filling up.
struct Weld : Index {
    Mesh &mesh;
    U limit;
    Weld(Mesh &m, U n) : Index(n), mesh(m), limit(n) { m.v.reserve(n / 2 + 2); }
    U insert(Vec p) {
        U k = bucket(bits(p.x) * 31 + bits(p.y) * 131 + bits(p.z));
        while (slots[k] != none) {
            Vec q = mesh.v[slots[k]];
            if (p.x == q.x && p.y == q.y && p.z == q.z) return slots[k];
            k = (k + 1) & mask;
        }
        if (mesh.v.size() >= limit) throw Ambiguous("Expected a closed triangular solid");
        slots[k] = U(mesh.v.size());
        mesh.v.push_back(p);
        return slots[k];
    }
};

U next(U h) { return h % 3 == 2 ? h - 2 : h + 1; }

// Half-edge pairing checks orientation and detects open or multiply used
// edges. Also check each vertex has exactly one cyclic fan (no pinches).
void topology(Mesh &m) {
    U n = U(m.f.size());
    if (!n) throw Ambiguous("Empty Boolean result");
    std::vector<U> twin(3 * n, none);
    auto at = [&](U i) { return m.f[i / 3][i % 3]; };
    m.edges.reserve(3 * n / 2);
    double volume = 0;
    {
        Index table(3 * n / 2);
        U count = 0;
        for (U i = 0; i < n; ++i) {
            Tri t = m.f[i];
            Vec a = m.v[t[0]], b = m.v[t[1]], c = m.v[t[2]];
            Vec normal = (b - a).cross(c - a);
            if (!(normal.dot(normal) > 0)) throw Ambiguous("Degenerate mesh triangle");
            volume += (a - m.v[0]).dot(normal);
            for (U j = 0; j < 3; ++j) {
                U h = 3 * i + j, p = at(h), q = at(next(h));
                U k = table.bucket((uint64_t(std::min(p, q)) << 32) | std::max(p, q));
                while (table.slots[k] != none) {
                    U other = table.slots[k];
                    U x = at(other), y = at(next(other));
                    if (p == x && q == y) throw Ambiguous("Non-manifold or misoriented edge");
                    if (p == y && q == x) {
                        if (twin[other] != none) throw Ambiguous("Multiply used mesh edge");
                        twin[h] = other;
                        twin[other] = h;
                        m.edges.push_back({p, q, i, other / 3});
                        break;
                    }
                    k = (k + 1) & table.mask;
                }
                if (twin[h] == none) {
                    if (++count > 3 * n / 2) throw Ambiguous("Open mesh edges");
                    table.slots[k] = h;
                }
            }
        }
    }
    if (!(volume > 0)) throw Ambiguous("Expected an outward facing solid with positive volume");
    std::vector<unsigned char> seen(m.v.size());
    for (U i = 0; i < twin.size(); ++i) {
        if (twin[i] == none) throw Ambiguous("Open mesh edge");
        if (twin[i] == none - 1) continue;
        if (seen[at(i)]++) throw Ambiguous("Non-manifold mesh vertex");
        U h = i;
        do {
            if (twin[h] >= twin.size()) throw Ambiguous("Incomplete mesh vertex fan");
            h = next(std::exchange(twin[h], none - 1));
        } while (h != i);
    }
    if (std::find(seen.begin(), seen.end(), 0) != seen.end()) throw Ambiguous("Isolated vertex");
}

Mesh read(const double *xyz, U n) {
    Mesh mesh;
    mesh.f.resize(n);
    {
        Weld weld(mesh, n);
        for (Tri &f : mesh.f)
            for (U &j : f.i) {
                Vec p{xyz[0], xyz[1], xyz[2]};
                xyz += 3;
                if (!(std::abs(p.x) <= 1e30 && std::abs(p.y) <= 1e30 && std::abs(p.z) <= 1e30))
                    throw std::invalid_argument("Invalid mesh coordinates");
                j = weld.insert(p);
            }
    }
    topology(mesh);
    return mesh;
}

double magnitude(Vec v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }

// Resolve an edge shared by both triangulations by breaking ties for
// connectivity only. Every emitted point must lie on the original edge and
// inside the original triangle. Never export positions from the shifted mesh.
Vec restore(const Mesh &src, const Mesh &dst, Hit h, double eps) {
    Edge e = src.edges[h.edge];
    Tri f = dst.f[h.face];
    Vec a = src.v[e.a], d = src.v[e.b] - a;
    Vec x = dst.v[f[0]], y = dst.v[f[1]], z = dst.v[f[2]];
    Vec n = (y - x).cross(z - x);
    double denom = n.dot(d);
    if (std::abs(denom) <= magnitude(n) * eps) throw Ambiguous("Parallel or coplanar mesh contact");
    double t = n.dot(x - a) / denom;
    if (std::abs(t - h.t) > 1e-5 || t < -1e-11 || t > 1 + 1e-11)
        throw Ambiguous("Unstable edge contact");
    Vec p = a + d * std::clamp(t, 0., 1.);
    for (U i = 0; i < 3; ++i) {
        Vec origin = dst.v[f[i]], edge = dst.v[f[(i + 1) % 3]] - origin;
        if (edge.cross(p - origin).dot(n) < -eps * magnitude(n) * magnitude(edge))
            throw Ambiguous("Unstable triangle contact");
    }
    if (magnitude(p - a) <= eps) return a;
    if (magnitude(p - src.v[e.b]) <= eps) return src.v[e.b];
    for (U i : f.i)
        if (magnitude(p - dst.v[i]) <= eps) return dst.v[i];
    // Avoid different signs of round-off on a shared coordinate plane.
    return {std::abs(p.x) < eps ? 0 : p.x, std::abs(p.y) < eps ? 0 : p.y,
            std::abs(p.z) < eps ? 0 : p.z};
}

void solve(const Mesh &a, Mesh &b, const char *ptx, U size, U ordinal, U op, Mesh &out, Stats &s) {
    using namespace bob_cuda;
    if (!ptx || !size) throw std::invalid_argument("Missing mesh query PTX");
    auto start = Clock::now();
    Device d;
    d.init(ordinal, ptx, size, s);
    s.init_ms = elapsed(start);

    Query q;
    Operand operands[2];
    double scale = 0;
    std::vector<Vec> original;
    try {
        query(d, a, b, s, operands);
    } catch (const Contact &) {
        for (Vec p : b.v)
            scale = std::max(scale, magnitude(p - b.v[0]));
        Vec shift = Vec{.374723, -.761957, .928241} * (0x1p-34 * scale);
        original = b.v;
        for (Vec &p : b.v)
            p = p + shift;
        s.retried = 1;
        query(d, a, b, s, operands);
        if (!s.crossings) throw Ambiguous("Tangent or coincident meshes");
    }

    start = Clock::now();
    Result mesh{};
    s.device_assembly = assembleDevice(d, operands, op, mesh);
    if (!s.device_assembly || s.retried) {
        auto transfer = Clock::now();
        downloadQuery(operands, q);
        s.copy_ms += elapsed(transfer);
    }
    if (!s.device_assembly) {
        // Very large rings or faces mixing holes with disconnected outer
        // loops use the host polygon assembler. Validation stays on device.
        Mesh host;
        assemble(a, b, q, op, host);
        if (host.f.empty()) throw Ambiguous("Empty Boolean result");
        size_t vb = host.v.size() * sizeof(Vec), fb = host.f.size() * sizeof(Tri);
        mesh = {d.alloc(vb), d.alloc(fb), U(host.v.size()), U(host.f.size())};
        CU(cuMemcpyHtoD(mesh.verts, host.v.data(), vb));
        CU(cuMemcpyHtoD(mesh.faces, host.f.data(), fb));
    }
    if (s.retried) {
        b.v.swap(original);
        std::vector<Vec> restored(b.v);
        restored.reserve(b.v.size() + s.crossings);
        for (Hit h : q.side[0].hits)
            restored.push_back(restore(a, b, h, 0x1p-41 * scale));
        for (Hit h : q.side[1].hits)
            restored.push_back(restore(b, a, h, 0x1p-41 * scale));
        if (a.v.size() + restored.size() != mesh.nv)
            throw Ambiguous("Invalid contact vertex count");
        CU(cuMemcpyHtoD(mesh.verts + a.v.size() * sizeof(Vec), restored.data(),
                        restored.size() * sizeof(Vec)));
    }
    s.assembly_ms = elapsed(start);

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
BOB_MESH_API void *bob_cuda_mesh_v2(const char *ptx, U size, const double *a, U na, const double *b,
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
        {
            Mesh left = read(a, na), right = read(b, nb);
            solve(left, right, ptx, size, ordinal, op, *result, *stats);
        }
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
