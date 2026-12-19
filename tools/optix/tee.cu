// Orthogonal union of two faceted cylinders, minus the two connected bores.
// Between successive Y events every polygonal section boundary is affine.
// Its intersection with the other cylinder is therefore a straight segment.
using U = unsigned;

// Positive half-width at abs(y), using the original polygon chords.
static __device__ double width(const double2 *arc, U last, double r, double y) {
    if (y >= r) return 0.0;
    U lo = 0, hi = last;
    while (hi - lo > 1) {
        U mid = (lo + hi) / 2;
        if (r * arc[mid].x <= y)
            lo = mid;
        else
            hi = mid;
    }
    double a = r * arc[lo].x, b = r * arc[hi].x;
    double t = (y - a) / (b - a);
    return r * (arc[lo].y + t * (arc[hi].y - arc[lo].y));
}

static __device__ void strip(uint3 *&out, U a, U b, bool reverse) {
    if (reverse) {
        U tmp = a;
        a = b;
        b = tmp;
    }
    // Corresponding points on the next section are 20 slots ahead.
    *out++ = make_uint3(a, b, b + 20);
    *out++ = make_uint3(a, b + 20, a + 20);
}

extern "C" __global__ void tee_mesh(const double *p, const double2 *arc, const double *ys,
                                    U rows, double3 *vertices, uint3 *faces) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    U last = U(p[6]) / 4;
    double y = ys[i], d = fabs(y);
    double zo = width(arc, last, p[0], d), xo = width(arc, last, p[2], d);
    double zi = width(arc, last, p[4], d), xi = width(arc, last, p[5], d);
    for (U side = 0; side < 2; ++side) {
        bool neg = side == 0;
        double s = neg ? -1.0 : 1.0, end = s * (0.5 * p[1]);
        U k = 20 * i + 10 * side;
        double3 *v = vertices + k;
        // Five points on each shell: end top/bottom, saddle, underside,
        // and branch rim. The opposite side shares the underside center.
        v[0] = make_double3(end, y, zo);
        v[1] = make_double3(end, y, -zo);
        v[2] = make_double3(s * xo, y, zo);
        v[3] = make_double3(0, y, -zo);
        v[4] = make_double3(s * xo, y, p[3]);
        v[5] = make_double3(end, y, zi);
        v[6] = make_double3(end, y, -zi);
        v[7] = make_double3(s * xi, y, zi);
        v[8] = make_double3(0, y, -zi);
        v[9] = make_double3(s * xi, y, p[3]);
        if (i + 1 == rows) continue;

        uint3 *out = faces + 36 * i + 18 * side;
        uint3 *limit = out + 18;
        double extent = fmax(d, fabs(ys[i + 1]));
        // Split the underside too, so that its edge at each extreme Y
        // shares the same midpoint as the two halves of the upper surface.
        strip(out, k + 2, k, neg);
        strip(out, k + 3, k + 1, !neg);
        strip(out, k + 5, k, !neg);
        strip(out, k + 1, k + 6, !neg);
        if (extent <= p[2]) {
            strip(out, k + 2, k + 4, !neg);
            strip(out, k + 9, k + 4, neg);
        }
        if (extent <= p[4]) {
            strip(out, k + 7, k + 5, !neg);
            strip(out, k + 8, k + 6, neg);
        }
        if (extent <= p[5]) strip(out, k + 7, k + 9, neg);
        while (out < limit) *out++ = make_uint3(0, 0, 0);
    }
}
