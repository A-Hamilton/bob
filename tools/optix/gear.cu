// Bob's radial union and two coaxial cuts, in the XY cross section.
// See src/ops.rt (bevel_profile, radial) and src/mesh.rt (revolve).
constexpr double tau = 6.283185307179586476925286766559;

struct Layout {
    unsigned root, teeth, bevel, bore, split, stride, layer;
    __device__ explicit Layout(const double *p)
        : root(unsigned(p[2])), teeth(unsigned(p[3])), bevel(unsigned(p[8])), bore(unsigned(p[10])),
          split(root + 2 * teeth), stride(2 * bevel + 3), layer(split + teeth * stride) {}
};

static __device__ void pair(double3 *v, unsigned i, unsigned layer, double x, double y, double z) {
    v[i] = make_double3(x, y, -z);
    v[i + layer] = make_double3(x, y, z);
}

extern "C" __global__ void gear_vertices(const double *p, double3 *v, uint2 *edges) {
    Layout g(p);
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    double z = p[1] * .5, s, c;
    if (i < g.root) {
        sincos(tau * i / g.root, &s, &c);
        pair(v, i, g.layer, p[0] * c, p[0] * s, z);
        edges[i] = make_uint2((i + 1) % g.root, 0);
    } else if (i >= g.split && i < g.layer) {
        unsigned tooth = (i - g.split) / g.stride, j = (i - g.split) % g.stride;
        sincos(tau * tooth / g.teeth, &s, &c);
        double tip = p[6] + p[4] * .5, h = p[5] * .5;
        // Last point inside each tooth fans the cap to the split root edges.
        double x = (tip + p[0]) * .5, y = 0;
        if (j + 1 < g.stride) {
            bool upper = j > g.bevel;
            double t = double(j % (g.bevel + 1)) / g.bevel;
            double a = (1 - t) * (1 - t), b = sqrt(2.) * t * (1 - t), d = t * t;
            double r = p[7] / (a + b + d);
            x = tip - r * (upper ? d : a);
            y = upper ? h - r * a : r * d - h;
        }
        pair(v, i, g.layer, c * x - s * y, s * x + c * y, z);
    } else if (i >= g.layer && i < g.layer + g.bore) {
        unsigned j = i - g.layer;
        sincos(tau * j / g.bore, &s, &c);
        // Identical segment counts and phases make the seam a single ring.
        double slope = (p[12] - p[11]) / p[13];
        double seam = p[14] + (p[9] - p[11]) / slope;
        double rim = p[11] + slope * (z - p[14]);
        unsigned k = 2 * g.layer + j;
        v[k] = make_double3(p[9] * c, p[9] * s, -z);
        v[k + g.bore] = make_double3(p[9] * c, p[9] * s, seam);
        v[k + 2 * g.bore] = make_double3(rim * c, rim * s, z);
    }
}

// Each tooth owns a disjoint interval of root edges. Locate both crossing
// segments by polar angle, then intersect their actual chords with the flanks.
extern "C" __global__ void gear_clip(const double *p, double3 *v, uint2 *edges) {
    Layout g(p);
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= g.teeth)
        return;
    double angle = tau * t / g.teeth, s, c;
    sincos(angle, &s, &c);
    double half = p[5] * .5, alpha = asin(half / p[0]);
    int lo = int(floor((angle - alpha) * g.root / tau));
    int hi = int(floor((angle + alpha) * g.root / tau));
    for (int j = lo + 1; j <= hi; ++j)
        edges[(j + int(g.root)) % int(g.root)].y = t + 1;
    for (unsigned side = 0; side < 2; ++side) {
        unsigned j = unsigned((side ? hi : lo) + int(g.root)) % g.root;
        unsigned next = (j + 1) % g.root, cut = g.root + 2 * t + side;
        double3 a = v[j], b = v[next];
        double ya = c * a.y - s * a.x, yb = c * b.y - s * b.x;
        double u = ((side ? half : -half) - ya) / (yb - ya);
        pair(v, cut, g.layer, a.x + u * (b.x - a.x), a.y + u * (b.y - a.y), p[1] * .5);
        edges[j].x = cut;
        edges[cut] = make_uint2(next, side ? 0 : t + 1);
    }
}

static __device__ void wall(uint3 *out, unsigned a, unsigned b, unsigned stride) {
    out[0] = make_uint3(a, b, b + stride);
    out[1] = make_uint3(a, b + stride, a + stride);
}

static __device__ void cap(uint3 *out, unsigned a, unsigned b, unsigned c, unsigned layer,
                           unsigned rise) {
    out[0] = make_uint3(c, b, a);
    out[1] = make_uint3(a + layer, b + layer, c + rise);
}

extern "C" __global__ void gear_faces(const double *p, const uint2 *edges, uint3 *faces) {
    Layout g(p);
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, bore = 2 * g.layer;
    if (i < g.split) {
        uint2 e = edges[i];
        // Merge the two regular polygons by edge-normal angle. A split edge
        // keeps the support vertex of its original chord. Ties advance the bore.
        unsigned j = i < g.root ? i : (e.x + g.root - 1) % g.root;
        unsigned k = ((2 * j + 1) * g.bore + g.root) / (2 * g.root) % g.bore;
        cap(faces + 4 * i, i, e.x, bore + k, g.layer, 2 * g.bore);
        if (e.y)
            cap(faces + 4 * i + 2, e.x, i, g.split + e.y * g.stride - 1, g.layer, g.layer);
        else
            wall(faces + 4 * i + 2, i, e.x, g.layer);
    } else if (i < g.layer) {
        unsigned t = (i - g.split) / g.stride, j = (i - g.split) % g.stride;
        unsigned a = j ? i - 1 : g.root + 2 * t;
        unsigned b = j + 1 == g.stride ? g.root + 2 * t + 1 : i;
        cap(faces + 4 * i, a, b, g.split + (t + 1) * g.stride - 1, g.layer, g.layer);
        wall(faces + 4 * i + 2, a, b, g.layer);
    } else if (i < g.layer + g.bore) {
        unsigned k = i - g.layer;
        unsigned j = ((2 * k + 1) * g.root + g.bore - 1) / (2 * g.bore) % g.root;
        unsigned a = bore + (k + 1) % g.bore, b = bore + k;
        uint3 *out = faces + 4 * g.layer + 6 * k;
        cap(out, a, b, j, 2 * g.bore, g.layer);
        wall(out + 2, a, b, g.bore);
        wall(out + 4, a + g.bore, b + g.bore, g.bore);
    }
}
