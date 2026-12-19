// Assemble directed face boundaries from the CUDA edge/face crossings.
// No coordinate matching: both meshes refer to the same vertex for each Hit.
#include "mesh_csg.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

namespace bob_mesh {
namespace {
constexpr U none = std::numeric_limits<U>::max();
using Loop = std::vector<U>;

void emit(Mesh &out, U a, U b, U c) {
    if (out.f.size() >= maxFaces) throw std::length_error("Boolean result exceeds face limit");
    out.f.push_back({{a, b, c}});
}

// Drop the dominant normal coordinate and use a right-handed local frame.
// The predicates only select existing indices. No clipping or snapping in 2D.
struct Plane {
    Mesh &out;
    U x, y;
    double uncertainty = 0, resolution = 0;

    Plane(Mesh &result, const Mesh &m, Tri t) : out(result) {
        Vec n = (m.v[t[1]] - m.v[t[0]]).cross(m.v[t[2]] - m.v[t[0]]);
        U z = std::abs(n.x) >= std::abs(n.y) ? 0 : 1;
        if (std::abs(n.z) > std::abs(n[z])) z = 2;
        x = (z + 1) % 3;
        y = (z + 2) % 3;
        if (n[z] < 0) std::swap(x, y);
        for (U i : t.i)
            uncertainty = std::max({uncertainty, std::abs(m.v[i][x]), std::abs(m.v[i][y])});
        resolution = uncertainty * 8 * std::numeric_limits<float>::epsilon();
        uncertainty *= 16 * std::numeric_limits<double>::epsilon();
    }

    long double cross(U a, U b, U c) const {
        const Vec &p = out.v[a], &q = out.v[b], &r = out.v[c];
        long double dx = static_cast<long double>(q[x]) - p[x];
        long double dy = static_cast<long double>(q[y]) - p[y];
        long double ex = static_cast<long double>(r[x]) - p[x];
        long double ey = static_cast<long double>(r[y]) - p[y];
        long double turn = dx * ey - dy * ex;
        // A cut across adjacent coplanar triangles creates collinear chains.
        // Do not use their interpolation roundoff as a positive-area ear.
        long double bound =
            uncertainty * (std::abs(dx) + std::abs(dy) + std::abs(ex) + std::abs(ey));
        return std::abs(turn) <= bound ? 0 : turn;
    }

    long double area(const Loop &p) const {
        long double sum = 0;
        for (size_t i = 2; i < p.size(); ++i)
            sum += cross(p[0], p[i - 1], p[i]);
        if (!std::isfinite(sum) || sum == 0) throw Ambiguous("Collapsed Boolean face loop");
        return sum;
    }

    bool contains(const Loop &p, U q) const {
        bool in = false;
        U a = p.back();
        for (U b : p) {
            double ay = out.v[a][y], by = out.v[b][y], qy = out.v[q][y];
            if ((ay > qy) != (by > qy) && (cross(a, b, q) > 0) == (by > ay)) in = !in;
            a = b;
        }
        return in;
    }

    bool intersects(U a, U b, U c, U d) const {
        for (U k : {x, y}) {
            double A = out.v[a][k], B = out.v[b][k], C = out.v[c][k], D = out.v[d][k];
            if (std::max(A, B) < std::min(C, D) || std::max(C, D) < std::min(A, B)) return false;
        }
        auto straddle = [](long double u, long double v) {
            return (u <= 0 && v >= 0) || (v <= 0 && u >= 0);
        };
        return straddle(cross(a, b, c), cross(a, b, d)) && straddle(cross(c, d, a), cross(c, d, b));
    }

    // Process holes rightmost first. A bridge going strictly right cannot hit
    // another unconnected hole. Only the current boundary needs a visibility test.
    void bridge(Loop &shell, const Loop &hole) const {
        U h = hole[0];
        std::vector<std::pair<double, size_t>> choices;
        for (size_t i = 0; i < shell.size(); ++i) {
            U p = shell[i];
            if (out.v[p][x] <= out.v[h][x]) continue;
            Vec d = out.v[p] - out.v[h];
            choices.emplace_back(d.dot(d), i);
        }
        std::sort(choices.begin(), choices.end());
        for (const auto &choice : choices) {
            size_t i = choice.second;
            U p = shell[i], prev = shell[i ? i - 1 : shell.size() - 1];
            U next = shell[(i + 1) % shell.size()];
            bool left = cross(prev, p, h) > 0, right = cross(p, next, h) > 0;
            if (cross(prev, p, next) >= 0 ? !(left && right) : !(left || right)) continue;
            bool visible = true;
            U a = shell.back();
            for (U b : shell) {
                if (a != p && b != p && intersects(h, p, a, b)) {
                    visible = false;
                    break;
                }
                a = b;
            }
            if (!visible) continue;
            // Traverse the cut twice, retaining the same indices at the seam.
            auto at = shell.begin() + static_cast<Loop::difference_type>(i + 1);
            auto pos = shell.insert(at, {h, p});
            shell.insert(pos, hole.begin(), hole.end());
            return;
        }
        throw Ambiguous("Could not connect an interior Boolean face loop");
    }

    bool ear(const Loop &p, U a, U b, U c, bool preferStable) const {
        // Prefer diagonals clear of the other vertices at GLB precision.
        // A barely convex chain across adjacent triangles can otherwise
        // produce a sliver whose normal flips after a uniform rescale.
        const auto &v = out.v;
        double gap = preferStable ? resolution : uncertainty;
        double margin =
            preferStable ? gap * (std::abs(v[a][x] - v[c][x]) + std::abs(v[a][y] - v[c][y])) : 0;
        if (cross(a, b, c) <= margin) return false;
        double x0 = std::min({v[a][x], v[b][x], v[c][x]}) - gap;
        double x1 = std::max({v[a][x], v[b][x], v[c][x]}) + gap;
        double y0 = std::min({v[a][y], v[b][y], v[c][y]}) - gap;
        double y1 = std::max({v[a][y], v[b][y], v[c][y]}) + gap;
        for (U q : p) {
            if (q == a || q == b || q == c) continue;
            if (v[q][x] < x0 || v[q][x] > x1 || v[q][y] < y0 || v[q][y] > y1) continue;
            if (preferStable && std::abs(cross(c, a, q)) <= margin &&
                (v[q] - v[a]).dot(v[q] - v[c]) < 0)
                return false;
            // Include the boundary: skipping a collinear vertex would introduce
            // a T junction against the neighboring source triangle.
            if (cross(a, b, q) >= 0 && cross(b, c, q) >= 0 && cross(c, a, q) >= -margin)
                return false;
        }
        return true;
    }

    // Rounding a near-straight chain can reverse a very thin triangle.
    // Exchange only internal diagonals of this planar polygon. An exchange
    // must preserve both orientations and improve the smaller altitude.
    void stabilize(size_t first) const {
        auto height = [&](Tri t) {
            Vec a = out.v[t[0]], b = out.v[t[1]], c = out.v[t[2]];
            Vec u = b - a, v = c - a, w = c - b;
            return cross(t[0], t[1], t[2]) / std::sqrt(std::max({u.dot(u), v.dot(v), w.dot(w)}));
        };
        auto &faces = out.f;
        if (faces.size() - first < 2) return;
        auto improve = [&](size_t i, long double h) {
            Tri f = faces[i];
            for (size_t j = first; j < faces.size(); ++j) {
                if (i == j) continue;
                Tri g = faces[j];
                for (U k = 0; k < 3; ++k) {
                    U a = f[k], b = f[(k + 1) % 3], c = f[(k + 2) % 3];
                    for (U l = 0; l < 3; ++l) {
                        if (g[l] != b || g[(l + 1) % 3] != a) continue;
                        U d = g[(l + 2) % 3];
                        Tri left{{a, d, c}}, right{{b, c, d}};
                        if (std::min(height(left), height(right)) > h) {
                            faces[i] = left;
                            faces[j] = right;
                            return;
                        }
                    }
                }
            }
        };
        for (size_t i = first; i < faces.size(); ++i) {
            auto h = height(faces[i]);
            if (h <= resolution) improve(i, h);
        }
    }

    void triangulate(Loop &p) const {
        size_t first = out.f.size();
        size_t i = 0, missed = 0;
        while (p.size() > 3) {
            U a = p[i ? i - 1 : p.size() - 1], b = p[i], c = p[(i + 1) % p.size()];
            if (ear(p, a, b, c, missed < p.size())) {
                emit(out, a, b, c);
                p.erase(p.begin() + static_cast<Loop::difference_type>(i));
                i = i ? i - 1 : p.size() - 1;
                missed = 0;
            } else {
                if (++missed == 2 * p.size()) throw Ambiguous("No valid ear in Boolean face");
                i = (i + 1) % p.size();
            }
        }
        if (cross(p[0], p[1], p[2]) <= 0) throw Ambiguous("Degenerate Boolean face triangle");
        emit(out, p[0], p[1], p[2]);
        stabilize(first);
    }

    void fill(std::vector<Loop> &loops, size_t count) const {
        if (count == 1) return triangulate(loops.front());
        std::vector<long double> areas;
        areas.reserve(count);
        bool hasHoles = false;
        for (size_t i = 0; i < count; ++i) {
            areas.push_back(area(loops[i]));
            if (areas.back() < 0) hasHoles = true;
        }
        if (!hasHoles) {
            for (size_t i = 0; i < count; ++i)
                triangulate(loops[i]);
            return;
        }
        std::vector<std::vector<size_t>> holes(count);
        auto byX = [&](U a, U b) { return out.v[a][x] < out.v[b][x]; };
        for (size_t i = 0; i < count; ++i) {
            if (areas[i] >= 0) continue;
            Loop &hole = loops[i];
            std::rotate(hole.begin(), std::max_element(hole.begin(), hole.end(), byX), hole.end());
            size_t parent = count;
            for (size_t j = 0; j < count; ++j)
                if (areas[j] > -areas[i] && (parent == count || areas[j] < areas[parent]) &&
                    contains(loops[j], hole[0]))
                    parent = j;
            if (parent == count) throw Ambiguous("Uncontained Boolean face hole");
            holes[parent].push_back(i);
        }
        for (size_t i = 0; i < count; ++i) {
            if (areas[i] < 0) continue;
            auto &cuts = holes[i];
            std::sort(cuts.begin(), cuts.end(),
                      [&](size_t a, size_t b) { return byX(loops[b][0], loops[a][0]); });
            for (size_t hole : cuts)
                bridge(loops[i], loops[hole]);
            triangulate(loops[i]);
        }
    }
};

struct Endpoint {
    U a, b, vertex;
    bool outgoing;
};

// Stable counting passes over bounded face indices preserve lexicographic
// (A, B) order. For sparse intersections avoid allocating face-sized tables.
void orderPairs(std::vector<Endpoint> &ends, size_t facesA, size_t facesB) {
    if (ends.size() < std::max(facesA, facesB)) {
        std::sort(ends.begin(), ends.end(), [](const Endpoint &x, const Endpoint &y) {
            return std::tie(x.a, x.b) < std::tie(y.a, y.b);
        });
        return;
    }
    std::vector<Endpoint> scratch(ends.size());
    auto scatter = [&](U Endpoint::*key, size_t faces) {
        std::vector<U> index(faces);
        for (const auto &e : ends)
            ++index[e.*key];
        std::exclusive_scan(index.begin(), index.end(), index.begin(), 0u);
        for (const auto &e : ends)
            scratch[index[e.*key]++] = e;
        scratch.swap(ends);
    };
    scatter(&Endpoint::b, facesB);
    scatter(&Endpoint::a, facesA);
}

struct Arc {
    U from, to, next;
};

struct Surface {
    const Mesh &mesh;
    const Side &side;
    U offset, base;
    bool inside;
    std::vector<U> head;
    std::vector<Arc> arcs;

    Surface(const Mesh &m, const Side &q, U v0, U hit0, bool keepInside)
        : mesh(m), side(q), offset(v0), base(hit0), inside(keepInside), head(m.f.size(), none) {
        if (q.inside.size() != m.v.size())
            throw Ambiguous("Missing Boolean vertex classifications");
    }

    bool keep(U v) const { return side.inside[v] == U(inside); }

    void arc(U face, U a, U b) {
        arcs.push_back({a, b, head[face]});
        head[face] = static_cast<U>(arcs.size() - 1);
    }

    // Traverse hits in edge order, keeping their original vertex indices.
    // A kept interval ending at a crossing needs an outgoing cut segment in
    // its left face, and an incoming segment in its right face.
    void crossings(Mesh &out, std::vector<Endpoint> &ends, U otherFaces, bool second,
                   bool reverse) {
        const auto &hits = side.hits;
        // The query supplies a contiguous run per edge, sorted by distance.
        U last = none;
        double prev = 0;
        bool active = false;
        for (U i = 0; i < hits.size(); ++i) {
            const Hit &h = hits[i];
            if (h.edge >= mesh.edges.size() || h.face >= otherFaces || !(h.t > 0 && h.t < 1))
                throw Ambiguous("Invalid Boolean edge crossing");
            const Edge &e = mesh.edges[h.edge];
            Vec p = mesh.v[e.a];
            out.v.push_back(p + (mesh.v[e.b] - p) * h.t);
            if (h.edge != last) {
                if (i && h.edge < last) throw Ambiguous("Unordered Boolean edge crossings");
                active = keep(e.a);
                last = h.edge;
            } else if (h.t <= prev) {
                throw Ambiguous("Coincident Boolean edge crossings");
            }
            prev = h.t;
            if (e.left >= mesh.f.size() || e.right >= mesh.f.size())
                throw Ambiguous("Invalid Boolean edge incidence");
            auto endpoint = [&](U face, bool outgoing) {
                if (second)
                    ends.push_back({h.face, face, base + i, outgoing == reverse});
                else
                    ends.push_back({face, h.face, base + i, outgoing});
            };
            endpoint(e.left, active);
            endpoint(e.right, !active);
            active = !active;
        }
    }

    // Close each clipped boundary with the kept portions of its original edges.
    void boundaries() {
        U cursor = 0;
        for (U i = 0; i < mesh.edges.size(); ++i) {
            Edge e = mesh.edges[i];
            bool active = keep(e.a);
            U prev = offset + e.a;
            auto interval = [&](U next) {
                if (active) {
                    if (head[e.left] != none) arc(e.left, prev, next);
                    if (head[e.right] != none) arc(e.right, next, prev);
                }
                prev = next;
            };
            while (cursor < side.hits.size() && side.hits[cursor].edge == i) {
                interval(base + cursor++);
                active = !active;
            }
            if (active != keep(e.b)) throw Ambiguous("Inconsistent Boolean crossing parity");
            interval(offset + e.b);
        }
    }

    void fill(Mesh &out, std::vector<U> &next) const {
        // Keep the loop buffers across faces. Dense grids can split a single
        // source triangle into dozens of small, disconnected polygons.
        std::vector<Loop> loops;
        for (U i = 0; i < mesh.f.size(); ++i) {
            Tri f = mesh.f[i];
            if (head[i] == none) {
                if (keep(f[0])) emit(out, offset + f[0], offset + f[1], offset + f[2]);
                continue;
            }
            for (U j = head[i]; j != none; j = arcs[j].next) {
                const Arc &a = arcs[j];
                if (next[a.from] != none) throw Ambiguous("Branching Boolean face boundary");
                next[a.from] = a.to;
            }
            size_t count = 0;
            for (U j = head[i]; j != none; j = arcs[j].next) {
                U first = arcs[j].from;
                if (next[first] == none) continue;
                if (count == loops.size()) loops.emplace_back();
                Loop &p = loops[count++];
                p.clear();
                U v = first;
                do {
                    if (next[v] == none) throw Ambiguous("Open Boolean face boundary");
                    p.push_back(v);
                    v = std::exchange(next[v], none);
                } while (v != first);
                if (p.size() < 3) throw Ambiguous("Short Boolean face loop");
            }
            Plane(out, mesh, f).fill(loops, count);
        }
    }
};
} // namespace

void assemble(const Mesh &a, const Mesh &b, const Query &query, U op, Mesh &result) {
    if (op > 2) throw std::invalid_argument("Unknown Boolean operation");
    const Side &qa = query.side[0], &qb = query.side[1];
    size_t hits = qa.hits.size() + qb.hits.size();
    size_t original = a.v.size() + b.v.size();
    if (hits > 2ull * maxHits || original + hits >= none)
        throw std::length_error("Boolean mesh too large");
    result = {};
    result.v.reserve(original + hits);
    if (hits > original)
        result.f.reserve(std::min<size_t>(maxFaces, a.f.size() + b.f.size() + 3 * hits));
    result.v.insert(result.v.end(), a.v.begin(), a.v.end());
    result.v.insert(result.v.end(), b.v.begin(), b.v.end());
    Surface A(a, qa, 0, static_cast<U>(original), op == 2);
    Surface B(b, qb, static_cast<U>(a.v.size()), static_cast<U>(original + qa.hits.size()),
              op != 0);
    {
        std::vector<Endpoint> ends;
        ends.reserve(2 * hits);
        // Each cut contributes one arc per operand. A clipped triangle has at
        // most three original sides, plus extra intervals from its edge hits.
        A.arcs.reserve(hits + qa.hits.size() + 3 * std::min(hits, a.f.size()));
        B.arcs.reserve(hits + qb.hits.size() + 3 * std::min(hits, b.f.size()));
        A.crossings(result, ends, static_cast<U>(b.f.size()), false, false);
        B.crossings(result, ends, static_cast<U>(a.f.size()), true, op == 1);
        orderPairs(ends, a.f.size(), b.f.size());
        for (size_t i = 0; i < ends.size(); i += 2) {
            Endpoint p = ends[i], q = ends[i + 1];
            if (p.a != q.a || p.b != q.b || p.outgoing == q.outgoing ||
                (i + 2 < ends.size() && ends[i + 2].a == p.a && ends[i + 2].b == p.b))
                throw Ambiguous("Expected two crossings per intersecting triangle pair");
            if (!p.outgoing) std::swap(p, q);
            A.arc(p.a, p.vertex, q.vertex);
            if (op == 1)
                B.arc(p.b, p.vertex, q.vertex);
            else
                B.arc(p.b, q.vertex, p.vertex);
        }
    }
    A.boundaries();
    B.boundaries();
    std::vector<U> next(hits ? result.v.size() : 0, none);
    A.fill(result, next);
    size_t start = result.f.size();
    B.fill(result, next);
    if (op == 1)
        for (size_t i = start; i < result.f.size(); ++i)
            std::swap(result.f[i].i[1], result.f[i].i[2]);
}
} // namespace bob_mesh
