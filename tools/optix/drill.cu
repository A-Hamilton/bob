// Both loops run CCW from their lowest, leftmost vertex. Merge their sorted
// edge directions to triangulate the annulus without a seam or a center fan.
struct Loop {
    const double2 *points;
    const unsigned *index; // null for the contiguous cutter profile
    unsigned count;

    __device__ double2 edge(unsigned i) const {
        unsigned next = i + 1 == count ? 0 : i + 1;
        double2 a = points[index ? index[i] : i], b = points[index ? index[next] : next];
        return make_double2(b.x - a.x, b.y - a.y);
    }
    __device__ static bool before(double2 a, double2 b) {
        bool first = a.y > 0 || (a.y == 0 && a.x >= 0);
        bool other = b.y > 0 || (b.y == 0 && b.x >= 0);
        return first != other ? first : a.x * b.y > a.y * b.x;
    }
    // The supporting vertex in the other loop for this edge's outward normal.
    // On parallel edges advance the plate edge first, then the cutter edge.
    __device__ unsigned support(double2 direction, bool upper) const {
        unsigned lo = 0, hi = count;
        while (lo < hi) {
            unsigned mid = (lo + hi) / 2;
            double2 v = edge(mid);
            if (upper ? !before(direction, v) : before(v, direction))
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo == count ? 0 : lo;
    }
};

static __device__ void wall(uint3 *out, unsigned a, unsigned b, unsigned layer) {
    out[0] = make_uint3(a, b, b + layer);
    out[1] = make_uint3(a, b + layer, a + layer);
}

extern "C" __global__ void drill_vertices(const double2 *xy, unsigned nodes, unsigned holes,
                                          unsigned sides, const unsigned *plan, unsigned loops,
                                          unsigned perimeter, double low, double high,
                                          double3 *points, uint3 *faces) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned layer = nodes + holes * sides;
    if (i >= layer)
        return;
    double2 p;
    if (i < nodes) {
        p = xy[i];
    } else {
        unsigned k = i - nodes;
        double2 c = xy[nodes + k / sides], r = xy[nodes + holes + k % sides];
        p = make_double2(c.x + r.x, c.y + r.y);
    }
    points[i] = make_double3(p.x, p.y, low);
    points[i + layer] = make_double3(p.x, p.y, high);
    if (i < perimeter) {
        const unsigned *boundary = plan + holes + 1 + loops;
        wall(faces + 2 * (loops + 2 * holes * sides + i), boundary[i],
             boundary[(i + 1) % perimeter], layer);
    }
}

extern "C" __global__ void drill_caps(const double2 *xy, unsigned nodes, unsigned holes,
                                      unsigned sides, const unsigned *plan, uint3 *faces) {
    unsigned h = blockIdx.x;
    unsigned start = plan[h], n = plan[h + 1] - start;
    unsigned base = nodes + h * sides, layer = nodes + holes * sides;
    Loop plate{xy, plan + holes + 1 + start, n};
    Loop ring{xy + nodes + holes, nullptr, sides};
    uint3 *out = faces + 2 * (start + 2 * h * sides);
    for (unsigned i = threadIdx.x; i < n + sides; i += blockDim.x) {
        unsigned a, b, c;
        if (i < n) {
            a = plate.index[i];
            b = plate.index[(i + 1) % n];
            c = base + ring.support(plate.edge(i), false);
        } else {
            unsigned k = i - n;
            a = base + (k + 1) % sides;
            b = base + k;
            c = plate.index[plate.support(ring.edge(k), true)];
            wall(out + 2 * (n + sides + k), a, b, layer);
        }
        out[2 * i] = make_uint3(c, b, a);
        out[2 * i + 1] = make_uint3(a + layer, b + layer, c + layer);
    }
}
