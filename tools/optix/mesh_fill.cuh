#pragma once

// Each thread owns one loop and its output span. Keep the ear order and the
// precision guards in sync with Plane in mesh_assemble.cpp. No extra vertices
// are introduced along shared edges. Holes are bridged in place.
namespace mesh_fill {
constexpr unsigned maxLoop = 1024;
constexpr unsigned maxLargeLoop = 9216;

__device__ inline double component(double3 p, unsigned k) {
    return k == 0 ? p.x : k == 1 ? p.y : p.z;
}

struct Plane {
    const double3 *v;
    unsigned x, y;
    double uncertainty, resolution;

    __device__ double2 point(unsigned i) const {
        double3 p = v[i];
        return make_double2(component(p, x), component(p, y));
    }

    // Work in a right-handed projection with the largest normal component.
    __device__ bool setup(uint3 f) {
        double3 n = ::cross(v[f.y] - v[f.x], v[f.z] - v[f.x]);
        unsigned z = fabs(n.x) >= fabs(n.y) ? 0 : 1;
        if (fabs(n.z) > fabs(component(n, z))) z = 2;
        double normal = component(n, z);
        if (!isfinite(normal) || normal == 0) return false;
        x = (z + (normal < 0 ? 2 : 1)) % 3;
        y = (z + (normal < 0 ? 1 : 2)) % 3;
        double2 a = point(f.x), b = point(f.y), c = point(f.z);
        double scale = fmax(fmax(fabs(a.x), fabs(a.y)),
                            fmax(fmax(fabs(b.x), fabs(b.y)), fmax(fabs(c.x), fabs(c.y))));
        uncertainty = scale * 0x1p-48; // 16 double epsilons
        resolution = scale * 0x1p-20;  // 8 float epsilons
        return true;
    }

    __device__ double turn(double2 p, double2 q, double2 r) const {
        double dx = q.x - p.x, dy = q.y - p.y, ex = r.x - p.x, ey = r.y - p.y;
        double area = dx * ey - dy * ex;
        double bound = uncertainty * (fabs(dx) + fabs(dy) + fabs(ex) + fabs(ey));
        return fabs(area) <= bound ? 0 : area;
    }

    __device__ bool ear(const unsigned *loop, unsigned n, uint3 f, bool stable) const {
        double2 a = point(f.x), b = point(f.y), c = point(f.z);
        double gap = stable ? resolution : uncertainty;
        double margin = stable ? gap * (fabs(a.x - c.x) + fabs(a.y - c.y)) : 0;
        if (!(turn(a, b, c) > margin)) return false;
        double x0 = fmin(a.x, fmin(b.x, c.x)) - gap, x1 = fmax(a.x, fmax(b.x, c.x)) + gap;
        double y0 = fmin(a.y, fmin(b.y, c.y)) - gap, y1 = fmax(a.y, fmax(b.y, c.y)) + gap;
        for (unsigned k = 0; k < n; ++k) {
            unsigned i = loop[k];
            if (i == f.x || i == f.y || i == f.z) continue;
            double2 p = point(i);
            if (p.x < x0 || p.x > x1 || p.y < y0 || p.y > y1) continue;
            double t = turn(c, a, p);
            if (stable && fabs(t) <= margin && ::dot(v[i] - v[f.x], v[i] - v[f.z]) < 0)
                return false;
            // A boundary vertex must stay on the cut. Skipping it creates a T junction.
            if (t >= -margin && turn(a, b, p) >= 0 && turn(b, c, p) >= 0) return false;
        }
        return true;
    }

    __device__ double height(uint3 f) const {
        double3 u = v[f.y] - v[f.x], w = v[f.z] - v[f.x], r = v[f.z] - v[f.y];
        double length = sqrt(fmax(::dot(u, u), fmax(::dot(w, w), ::dot(r, r))));
        return turn(point(f.x), point(f.y), point(f.z)) / length;
    }

    // Exchange an internal diagonal only when both replacement triangles
    // preserve orientation and improve on the short projected altitude.
    __device__ bool exchange(uint3 f, uint3 g, double h, uint3 &first, uint3 &second) const {
#pragma unroll 1
        for (unsigned k = 0; k < 3; ++k) {
#pragma unroll 1
            for (unsigned l = 0; l < 3; ++l) {
                if (g.x == f.y && g.y == f.x) {
                    uint3 left = make_uint3(f.x, g.z, f.z);
                    uint3 right = make_uint3(f.y, f.z, g.z);
                    if (height(left) > h && height(right) > h) {
                        first = left;
                        second = right;
                        return true;
                    }
                }
                g = make_uint3(g.y, g.z, g.x);
            }
            f = make_uint3(f.y, f.z, f.x);
        }
        return false;
    }
    __device__ void improve(uint3 *out, unsigned count, unsigned i, double h) const {
        for (unsigned j = 0; j < count; ++j)
            if (i != j && exchange(out[i], out[j], h, out[i], out[j])) return;
    }
};

__device__ inline bool straddles(double u, double v) {
    return (u <= 0 && v >= 0) || (v <= 0 && u >= 0);
}

__device__ inline bool intersects(const Plane &plane, double2 a, double2 b, double2 c, double2 d) {
    if (fmax(a.x, b.x) < fmin(c.x, d.x) || fmax(c.x, d.x) < fmin(a.x, b.x) ||
        fmax(a.y, b.y) < fmin(c.y, d.y) || fmax(c.y, d.y) < fmin(a.y, b.y))
        return false;
    return straddles(plane.turn(a, b, c), plane.turn(a, b, d)) &&
           straddles(plane.turn(c, d, a), plane.turn(c, d, b));
}

__device__ inline void flip(unsigned *p, unsigned n) {
    for (unsigned i = 0; i < n / 2; ++i) {
        unsigned t = p[i];
        p[i] = p[n - 1 - i];
        p[n - 1 - i] = t;
    }
}

__device__ inline void rotate(unsigned *p, unsigned split, unsigned n) {
    if (split == 0 || split == n) return;
    flip(p, split);
    flip(p + split, n - split);
    flip(p, n);
}

// Connect one clockwise hole to a counterclockwise shell. The rightmost hole
// vertex can see a shell vertex strictly to its right without crossing the hole.
// Use the nearest visible candidate, breaking ties by its index as on the CPU.
__device__ inline bool bridge(const double3 *verts, uint3 original, unsigned *loop, unsigned outer,
                              unsigned inner) {
    if (outer < 3 || inner < 3 || outer > maxLargeLoop || inner > maxLargeLoop ||
        outer + inner + 2 > maxLargeLoop)
        return false;
    Plane plane{};
    plane.v = verts;
    if (!plane.setup(original)) return false;
    unsigned *hole = loop + outer, h = 0;
    for (unsigned i = 1; i < inner; ++i)
        if (plane.point(hole[i]).x > plane.point(hole[h]).x) h = i;
    double2 q = plane.point(hole[h]);
    bool inside = false;
    double2 prev = plane.point(loop[outer - 1]);
    for (unsigned i = 0; i < outer; ++i) {
        double2 p = plane.point(loop[i]);
        if ((prev.y > q.y) != (p.y > q.y) && (plane.turn(prev, p, q) > 0) == (p.y > prev.y))
            inside = !inside;
        prev = p;
    }
    if (!inside) return false;
    // Find the closest plausible endpoint before testing visibility. Testing
    // every successive distance record against every edge can take quadratic
    // time for a second hole in a finely tessellated ring.
    unsigned best = outer;
    double previous = -1;
    unsigned rejected = 0;
    for (unsigned attempt = 0; attempt < 32; ++attempt) {
        double distance = 0;
        best = outer;
        for (unsigned i = 0; i < outer; ++i) {
            double2 p = plane.point(loop[i]);
            if (p.x <= q.x) continue;
            double3 delta = verts[loop[i]] - verts[hole[h]];
            double d = ::dot(delta, delta);
            if (d < previous || (d == previous && i <= rejected) || (best < outer && d >= distance))
                continue;
            double2 a = plane.point(loop[i ? i - 1 : outer - 1]);
            double2 b = plane.point(loop[i + 1 == outer ? 0 : i + 1]);
            bool left = plane.turn(a, p, q) > 0, right = plane.turn(p, b, q) > 0;
            if (plane.turn(a, p, b) >= 0 ? !(left && right) : !(left || right)) continue;
            best = i;
            distance = d;
        }
        if (best == outer) return false;
        double2 p = plane.point(loop[best]);
        bool visible = true;
        for (unsigned j = 0; j < outer; ++j) {
            unsigned u = loop[j ? j - 1 : outer - 1], w = loop[j];
            if (u != loop[best] && w != loop[best] &&
                intersects(plane, q, p, plane.point(u), plane.point(w))) {
                visible = false;
                break;
            }
        }
        if (visible) break;
        previous = distance;
        rejected = best;
        best = outer;
    }
    if (best == outer) return false;
    // Put the hole's first vertex on the bridge and traverse the bridge in
    // both directions, retaining shared indices. Both rotations are in place.
    rotate(hole, h, inner);
    hole[inner] = hole[0];
    hole[inner + 1] = loop[best];
    unsigned at = best + 1;
    rotate(loop + at, outer - at, outer + inner + 2 - at);
    return true;
}

__device__ inline bool triangulate(const double3 *verts, uint3 original, unsigned *loop,
                                   unsigned length, uint3 *output, bool reverse) {
    if (length < 3 || length > maxLoop) return false;
    Plane plane{};
    plane.v = verts;
    if (!plane.setup(original)) return false;
    double area = 0;
    double2 origin = plane.point(loop[0]);
    for (unsigned i = 2; i < length; ++i)
        area += plane.turn(origin, plane.point(loop[i - 1]), plane.point(loop[i]));
    if (!(area > 0) || !isfinite(area)) return false;

    unsigned i = 0, missed = 0, n = length;
    while (n > 3) {
        uint3 f = make_uint3(loop[i ? i - 1 : n - 1], loop[i], loop[i + 1 == n ? 0 : i + 1]);
        // Try all diagonals at float32 precision before relaxing the margin.
        if (plane.ear(loop, n, f, missed < n)) {
            output[length - n] = f;
            --n;
            for (unsigned k = i; k < n; ++k)
                loop[k] = loop[k + 1];
            i = i ? i - 1 : n - 1;
            missed = 0;
        } else {
            if (++missed == 2 * n) return false;
            if (++i == n) i = 0;
        }
    }
    if (length > 3 &&
        !(plane.turn(plane.point(loop[0]), plane.point(loop[1]), plane.point(loop[2])) > 0))
        return false;
    unsigned count = length - 2;
    output[count - 1] = make_uint3(loop[0], loop[1], loop[2]);
    if (count > 1) {
        for (unsigned j = 0; j < count; ++j) {
            double h = plane.height(output[j]);
            if (h <= plane.resolution) plane.improve(output, count, j, h);
        }
    }
    if (reverse) {
        for (unsigned j = 0; j < count; ++j) {
            uint3 f = output[j];
            output[j] = make_uint3(f.x, f.z, f.y);
        }
    }
    return true;
}
} // namespace mesh_fill
