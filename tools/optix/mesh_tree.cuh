// A linear BVH over triangle bounds. The ordering, bounds and traversal
// links all stay on the device. Input face indices remain unchanged.
#pragma once
namespace mesh_tree {
D V lower(V a, V b) { return make_double3(fmin(a.x, b.x), fmin(a.y, b.y), fmin(a.z, b.z)); }
D V upper(V a, V b) { return make_double3(fmax(a.x, b.x), fmax(a.y, b.y), fmax(a.z, b.z)); }

// Reduce the extent in two stages. The second launch uses a single block.
extern "C" __global__ void mesh_extent(const V *v, U n, V *out, U stride) {
    __shared__ V lo[256], hi[256];
    U lane = threadIdx.x;
    V a = v[0], b = v[stride - 1];
    for (U i = blockIdx.x * blockDim.x + lane; i < n; i += gridDim.x * blockDim.x) {
        a = lower(a, v[stride * i]);
        b = upper(b, v[stride * i + stride - 1]);
    }
    lo[lane] = a;
    hi[lane] = b;
    __syncthreads();
    for (U k = 128; k; k /= 2) {
        if (lane < k) {
            lo[lane] = lower(lo[lane], lo[lane + k]);
            hi[lane] = upper(hi[lane], hi[lane + k]);
        }
        __syncthreads();
    }
    if (!lane) {
        out[2 * blockIdx.x] = lo[0];
        out[2 * blockIdx.x + 1] = hi[0];
    }
}

D U spread(double x, double extent) {
    U q = extent > 0 ? U(fmin(1023., fmax(0., x / extent * 1024.))) : 0u;
    q = (q | (q << 16)) & 0x030000ff;
    q = (q | (q << 8)) & 0x0300f00f;
    q = (q | (q << 4)) & 0x030c30c3;
    return (q | (q << 2)) & 0x09249249;
}
extern "C" __global__ void mesh_keys(const V *v, const uint3 *f, const V *bounds, U nf, U *keys,
                                     U *order) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) return;
    uint3 t = f[i];
    V a = v[t.x], b = v[t.y], c = v[t.z];
    V p = (lower(a, lower(b, c)) + upper(a, upper(b, c))) * 0.5 - bounds[0];
    V s = bounds[1] - bounds[0];
    keys[i] = spread(p.x, s.x) | (spread(p.y, s.y) << 1) | (spread(p.z, s.z) << 2);
    order[i] = i;
}

// Stable least-significant-digit radix passes. The histogram is digit
// major, so a single scan gives the starting offset of every block/bin.
extern "C" __global__ void mesh_digits(const U *keys, const U *order, U n, U shift, U *hist,
                                       U *rank) {
    __shared__ U bins[8][16];
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane < 16) bins[warp][lane] = 0;
    __syncthreads();
    U digit = i < n ? ((keys[order[i]] >> shift) & 15u) : 16;
    U peers = __match_any_sync(~0u, digit);
    if (i < n && __ffs(peers) == int(lane) + 1) bins[warp][digit] = __popc(peers);
    __syncthreads();
    if (threadIdx.x < 16) {
        U bin = threadIdx.x, total = 0;
        for (U w = 0; w < 8; ++w) {
            U k = bins[w][bin];
            bins[w][bin] = total;
            total += k;
        }
        hist[bin * gridDim.x + blockIdx.x] = total;
    }
    __syncthreads();
    if (i < n) rank[i] = bins[warp][digit] + __popc(peers & ((1u << lane) - 1u));
}
extern "C" __global__ void mesh_scatter(const U *keys, const U *order, U n, U shift,
                                        const U *starts, const U *rank, U *out) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U id = order[i], digit = (keys[id] >> shift) & 15u;
    out[starts[digit * gridDim.x + blockIdx.x] + rank[i]] = id;
}

// Every level has a known number of equal-size subtrees. A subtree of
// 'span' leaves occupies 2*span-1 nodes in preorder. Each right turn on
// the route to that subtree skips one less node than a full power of two.
extern "C" __global__ void mesh_level(const V *v, const uint3 *f, U nf, const U *order, Node *nodes,
                                      U depth, U span) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U width = 1u << depth;
    if (i >= width) return;
    U node = 2 * span * i + depth - __popc(i);
    Node out{};
    out.skip = node + 2 * span - 1;
    if (span == 1) {
        out.begin = U((static_cast<unsigned long long>(nf) * i) >> depth);
        out.count = U((static_cast<unsigned long long>(nf) * (i + 1)) >> depth) - out.begin;
        V p = v[f[order[out.begin]].x];
        out.lo = out.hi = p;
        for (U k = 0; k < out.count; ++k) {
            uint3 t = f[order[out.begin + k]];
            V a = v[t.x], b = v[t.y], c = v[t.z];
            out.lo = lower(out.lo, lower(a, lower(b, c)));
            out.hi = upper(out.hi, upper(a, upper(b, c)));
        }
    } else {
        out.lo = lower(nodes[node + 1].lo, nodes[node + span].lo);
        out.hi = upper(nodes[node + 1].hi, nodes[node + span].hi);
    }
    nodes[node] = out;
}
} // namespace mesh_tree
