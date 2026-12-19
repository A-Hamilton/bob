// Coordinates are the sorted, distinct box endpoints on each axis. Membership
// is constant within each open interval, so no sampling or rounding is needed.
using U = unsigned;

extern "C" __global__ void box_fill(const U *bounds, U groups, U sx, U sy, U bit, U *cells) {
    const U *p = bounds + 6 * (blockIdx.x / groups);
    U dx = p[3] - p[0], dy = p[4] - p[1], dz = p[5] - p[2];
    U start = (blockIdx.x % groups) * blockDim.x + threadIdx.x;
    for (U i = start; i < dx * dy * dz; i += blockDim.x * groups) {
        U x = p[0] + i % dx, y = p[1] + i / dx % dy, z = p[2] + i / (dx * dy);
        atomicOr(cells + x + sx * (y + sy * z), bit);
    }
}

static __device__ bool inside(U flags, U op) {
    return op == 0 ? flags != 0 : op == 1 ? flags == 1 : flags == 3;
}

// On each of the six faces of a vertex's 2x2x2 neighborhood, a checkerboard
// creates four sheets incident on one edge. After excluding those, disconnected
// inside or outside octants can only be a pair of opposite corners.
static __device__ bool checker(U a, U b, U c, U d) {
    return a == d && b == c && a != b;
}

extern "C" __global__ void box_check(const U *cells, U sx, U sy, U sz, U op, U *error) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (sx + 1) * (sy + 1) * (sz + 1)) return;
    U x = i % (sx + 1), y = i / (sx + 1) % (sy + 1), z = i / ((sx + 1) * (sy + 1));
    U near = 0, both = 0, bits = 0, m[8];
#pragma unroll
    for (U j = 0; j < 8; ++j) {
        U a = x - (j & 1), b = y - (j >> 1 & 1), c = z - (j >> 2);
        U flags = a < sx && b < sy && c < sz ? cells[a + sx * (b + sy * c)] : 0;
        near |= flags;
        both |= flags == 3;
        m[j] = inside(flags, op);
        bits |= m[j] << j;
    }
    if (op && near == 3 && !both) atomicOr(error, 1u);
    if (!bits || bits == 255) return;
    U pair = __popc(bits) == 6 ? bits ^ 255u : bits;
    if (pair == 129 || pair == 66 || pair == 36 || pair == 24 ||
        checker(m[0], m[1], m[2], m[3]) || checker(m[4], m[5], m[6], m[7]) ||
        checker(m[0], m[1], m[4], m[5]) || checker(m[2], m[3], m[6], m[7]) ||
        checker(m[0], m[2], m[4], m[6]) || checker(m[1], m[3], m[5], m[7]))
        atomicOr(error, 2u);
}

extern "C" __global__ void box_surface(const U *cells, U sx, U sy, U sz, U op, U *codes,
                                       U *counts) {
    U t = threadIdx.x, i = blockIdx.x * blockDim.x + t, n = sx * sy * sz;
    U mask = 0;
    if (i < n && inside(cells[i], op)) {
        U x = i % sx, y = i / sx % sy, z = i / (sx * sy);
        if (!x || !inside(cells[i - 1], op)) mask |= 1;
        if (x + 1 == sx || !inside(cells[i + 1], op)) mask |= 2;
        if (!y || !inside(cells[i - sx], op)) mask |= 4;
        if (y + 1 == sy || !inside(cells[i + sx], op)) mask |= 8;
        if (!z || !inside(cells[i - sx * sy], op)) mask |= 16;
        if (z + 1 == sz || !inside(cells[i + sx * sy], op)) mask |= 32;
    }
    // A per-block scan preserves a deterministic order without a global
    // atomic for each exposed rectangle. The host scans just the block totals.
    __shared__ U prefix[256];
    U count = __popc(mask);
    prefix[t] = count;
    for (U stride = 1; stride < blockDim.x; stride *= 2) {
        __syncthreads();
        U add = t >= stride ? prefix[t - stride] : 0;
        __syncthreads();
        prefix[t] += add;
    }
    if (t == blockDim.x - 1) counts[blockIdx.x] = prefix[t];
    if (i < n) codes[i] = ((prefix[t] - count) << 6) | mask;
}

extern "C" __global__ void box_emit(const U *codes, const U *offsets, U sx, U sy, U n,
                                    uint3 *triangles) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !(codes[i] & 63)) return;
    U x = i % sx, y = i / sx % sy, z = i / (sx * sy);
    U step[] = {1, sx + 1, (sx + 1) * (sy + 1)};
    U base = x + y * step[1] + z * step[2];
    U out = 2 * (offsets[blockIdx.x] + (codes[i] >> 6));
#pragma unroll
    for (U face = 0; face < 6; ++face) {
        if (!(codes[i] & (1u << face))) continue;
        U axis = face / 2, positive = face & 1;
        U a = base + positive * step[axis];
        // Cyclic tangent axes give +X, +Y, +Z. Reverse for negative faces.
        U b = a + step[(axis + 2 - positive) % 3];
        U d = a + step[(axis + 1 + positive) % 3];
        U c = b + d - a;
        triangles[out++] = make_uint3(a, b, c);
        triangles[out++] = make_uint3(a, c, d);
    }
}
