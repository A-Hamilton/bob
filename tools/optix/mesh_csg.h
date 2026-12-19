#pragma once

#include <stdexcept>
#include <vector>

namespace bob_mesh {
using U = unsigned;
struct Vec {
    double x, y, z;
    double operator[](U k) const { return k == 0 ? x : k == 1 ? y : z; }
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double t) const { return {x * t, y * t, z * t}; }
    double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
    Vec cross(Vec b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
};
struct Tri {
    U i[3];
    U operator[](U k) const { return i[k]; }
};
struct Edge {
    U a, b, left, right;
};
struct Mesh {
    std::vector<Vec> v;
    std::vector<Tri> f;
    std::vector<Edge> edges;
};
struct Hit {
    U edge, face;
    double t;
};
struct Side {
    std::vector<U> inside;
    std::vector<Hit> hits;
};
struct Query {
    Side side[2];
};
struct Stats {
    char device[128], error[2048];
    float init_ms, compute_ms, copy_ms;
    U ordinal, nverts, ntris, crossings, retried;
};
constexpr U maxFaces = 1u << 23;
constexpr U maxHits = 1u << 21;
struct Ambiguous : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Contact : Ambiguous {
    using Ambiguous::Ambiguous;
};

void query(const Mesh &a, const Mesh &b, const char *ptx, U ptSize, U ordinal, Query &out,
           Stats &stats);
void assemble(const Mesh &a, const Mesh &b, const Query &query, U op, Mesh &result);
} // namespace bob_mesh
