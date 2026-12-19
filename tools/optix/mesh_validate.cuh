// Input indexing, final mesh compaction and manifold checks for mesh_query.cu.
// Null corners denotes the original double-precision triangle soup. For output,
// corners indexes the assembled mesh, welded at STL / GLB precision.
// Each launch operates on one private context's scratch buffers.
namespace validation {
constexpr U absent = ~0u;
using Count = unsigned long long;

D V rounded(V p) { return make_double3(float(p.x), float(p.y), float(p.z)); }
D U bits(double x) {
    // Equal signed zeros must hash alike. Preserve the first corner's actual
    // bits when emitting the vertex and compare all 64 bits of precision.
    Count u = x == 0 ? 0 : Count(__double_as_longlong(x));
    return U(u >> 32) ^ U(u);
}
D U mix(U x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Only referenced vertices participate. The table owner may vary across
// launches, but atomicMin selects the earliest corner, just like CPU welding.
extern "C" __global__ void mesh_weld(const V *v, U nv, const U *corners, U n, U *table, U mask,
                                     U *reps, U *first, U *error) {
    U h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n) return;
    U i = corners ? corners[h] : h;
    if (i >= nv) {
        atomicMin(error, 1u);
        return;
    }
    V p = corners ? rounded(v[i]) : v[i];
    if (!(isfinite(p.x) && isfinite(p.y) && isfinite(p.z)) || (!corners && sizeOf(p) > 1e30)) {
        atomicMin(error, 1u);
        return;
    }
    U k = mix(bits(p.x) * 31u + bits(p.y) * 131u + bits(p.z)) & mask;
    for (;;) {
        U id = atomicCAS(table + k, absent, i);
        if (id == absent) id = i;
        V q = corners ? rounded(v[id]) : v[id];
        if (id == i || (p.x == q.x && p.y == q.y && p.z == q.z)) {
            reps[h] = id;
            atomicMin(first + id, h);
            return;
        }
        k = (k + 1) & mask;
    }
}

// All blocks have 256 lanes. Scan first within each warp, then combine the
// warp totals in warp zero. All threads participate, including padding.
template <class T> D T warpSum(T x) {
    for (U step = 1; step < 32; step <<= 1) {
        T prev = __shfl_up_sync(~0u, x, step);
        if ((threadIdx.x & 31) >= step) x += prev;
    }
    return x;
}
template <class T> D T scan(T value, T &sum) {
    __shared__ T partial[32];
    U lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    T inclusive = warpSum(value);
    if (lane == 31) partial[warp] = inclusive;
    __syncthreads();
    if (!warp) {
        T end = warpSum(lane < warps ? partial[lane] : T(0));
        if (lane < warps) partial[lane] = end;
    }
    __syncthreads();
    sum = partial[warps - 1];
    T result = (warp ? partial[warp - 1] : T(0)) + inclusive - value;
    __syncthreads();
    return result;
}

D bool keep(const U *r) { return r[0] != r[1] && r[1] != r[2] && r[2] != r[0]; }

// Pack the two exclusive prefixes into one addition. Neither the vertex
// nor triangle count can reach 2^32 under the mesh limits.
extern "C" __global__ void mesh_ranks(const U *reps, const U *first, U nf, Count *rank,
                                      Count *base) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    Count n = 0, total;
    if (i < nf) {
        n = Count(keep(reps + 3 * i)) << 32;
        for (U h = 3 * i; h < 3 * i + 3; ++h)
            n += (first[reps[h]] == h);
    }
    Count prefix = scan(n, total);
    if (i < nf) rank[i] = prefix;
    if (!threadIdx.x) base[blockIdx.x] = total;
}

extern "C" __global__ void mesh_bases(Count *base, U n) {
    Count offset = 0;
    for (U i = 0; i < n; i += blockDim.x) {
        U j = i + threadIdx.x;
        Count total, local = scan(j < n ? base[j] : 0ull, total);
        if (j < n) base[j] = offset + local;
        offset += total;
    }
    if (!threadIdx.x) base[n] = offset;
}

// The assembler also needs an exclusive scan of arbitrary counts. Keep
// 64-bit block totals until the host has checked the aggregate for overflow.
extern "C" __global__ void mesh_local_scan(U *counts, U n, Count *base) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    Count total, rank = scan(i < n ? Count(counts[i]) : 0ull, total);
    if (i < n) counts[i] = U(rank);
    if (!threadIdx.x) base[blockIdx.x] = total;
}
extern "C" __global__ void mesh_offsets(U *counts, U n, const Count *base) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) counts[i] += U(base[blockIdx.x]);
    if (!i) counts[n] = U(base[gridDim.x]);
}

extern "C" __global__ void mesh_vertices(const V *v, const U *corners, const U *reps,
                                         const U *first, U nf, const Count *rank, const Count *base,
                                         U *remap, V *out) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) return;
    U pos = U(base[blockIdx.x] + rank[i]);
    for (U h = 3 * i; h < 3 * i + 3; ++h) {
        U id = reps[h];
        if (first[id] == h) {
            remap[id] = pos;
            out[pos++] = corners ? rounded(v[corners[h]]) : v[h];
        }
    }
}

// A collapsed edge can disappear at STL precision. Remaining triangles must
// preserve their orientation and the entire result must pass the fan checks.
extern "C" __global__ void mesh_triangles(const V *v, const U *corners, const U *reps,
                                          const U *remap, U nf, const Count *rank,
                                          const Count *base, const V *vertices, uint3 *faces,
                                          double *volumes, U *error) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    double volume = 0, sum;
    if (i < nf && keep(reps + 3 * i)) {
        U a = remap[reps[3 * i]], b = remap[reps[3 * i + 1]], c = remap[reps[3 * i + 2]];
        U pos = U((base[blockIdx.x] + rank[i]) >> 32);
        faces[pos] = make_uint3(a, b, c);
        V p = vertices[a], n = cross(vertices[b] - p, vertices[c] - p);
        V original = n;
        if (corners) {
            V x = v[corners[3 * i]], y = v[corners[3 * i + 1]], z = v[corners[3 * i + 2]];
            original = cross(y - x, z - x);
        }
        if (!(dot(original, n) > 0)) atomicMin(error, 2u);
        volume = dot(p - vertices[0], n);
    }
    scan(volume, sum);
    if (!threadIdx.x) volumes[blockIdx.x] = sum;
}

extern "C" __global__ void mesh_volume(const double *volumes, U n, U *error) {
    double v = 0, sum;
    for (U i = threadIdx.x; i < n; i += blockDim.x)
        v += volumes[i];
    scan(v, sum);
    if (!threadIdx.x && (!(sum > 0) || !isfinite(sum))) atomicMin(error, 3u);
}

D U next(U h) { return h % 3 == 2 ? h - 2 : h + 1; }

// Each undirected edge must admit exactly one reversed partner. The table
// always has more slots than half-edges, even for an open input mesh.
extern "C" __global__ void mesh_pair_edges(const U *f, U n, U *table, U mask, U *twin, U *head,
                                           U *degree, U *error) {
    U h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n) return;
    U a = f[h], b = f[next(h)];
    if (!atomicAdd(degree + a, 1u)) head[a] = h;
    U k = mix(min(a, b) * 0x9e3779b9u + max(a, b)) & mask;
    for (;;) {
        U other = atomicCAS(table + k, absent, h);
        if (other == absent) return;
        U x = f[other], y = f[next(other)];
        if (a == x && b == y) {
            atomicMin(error, 4u);
            return;
        }
        if (a == y && b == x) {
            if (atomicCAS(twin + other, absent, h) != absent) atomicMin(error, 4u);
            twin[h] = other;
            return;
        }
        k = (k + 1) & mask;
    }
}

// A single cycle through every outgoing half-edge excludes isolated
// vertices, open edges and pinches. The walk is bounded by the degree.
extern "C" __global__ void mesh_fans(const U *twin, const U *head, const U *degree, U nv,
                                     U *error) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    U count = degree[i];
    if (count < 3) {
        atomicMin(error, 5u);
        return;
    }
    U start = head[i], h = start;
    for (U k = 0; k < count; ++k) {
        U t = twin[h];
        if (t == absent) {
            atomicMin(error, 5u);
            return;
        }
        h = next(t);
        if ((h == start) != (k + 1 == count)) {
            atomicMin(error, 5u);
            return;
        }
    }
}

// CPU indexing emits an edge when it sees its second half. Scan those
// flags in source order so both the chosen direction and the ordinal are
// independent of which CUDA thread first claimed a hash bucket.
extern "C" __global__ void mesh_edge_flags(const U *twin, U n, U *flags) {
    U h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h < n) flags[h] = twin[h] < h;
}
extern "C" __global__ void mesh_emit_edges(const U *f, const U *twin, U n, const U *offsets,
                                           uint4 *edges) {
    U h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h < n && twin[h] < h) edges[offsets[h]] = make_uint4(f[h], f[next(h)], h / 3, twin[h] / 3);
}
} // namespace validation
