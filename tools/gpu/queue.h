// The paths of a band of rows as a queue. In one loop the 32 or 64 lanes of a group wait for each
// other at every step: one is in glass, one in the shade of a wood, one still looking for a surface.
// Here each kind of work is a kernel of its own, and takes the paths that need it from a list.
//
// Every pixel of the band has a slot, which goes through its samples one after the other, with the
// random numbers and the sums that trace_pixels would have. A round is
//   bob_extend        on to the next surface; a path that ended gives way to the next sample first
//   bob_shade         surfaces that let nothing through
//   bob_shade_clear   glass, water and the like
//   bob_shadow        the ways to the lights that those two found
// Each kernel gets the most there can be to do, and lanes past the end of its list do nothing.

// Lists in j.out: their lengths, then the slots with a ray for this round and for the next, those at
// a surface of either kind, and the shadow rays.
enum { RAYS, MORE_RAYS, SOLID, CLEAR, SHADOWS, LISTS = 8 };

struct Queue {
    uint *lists, slots;
    float4 *state;     // PARTS rows of a float4 per slot: a path, then the surface it is at
    float4 *shadows;   // three per slot and light
    Branch *pending;   // three per slot
    uint lights;

    float4 &at(uint slot, uint part) const { return state[part * slots + slot]; }
    uint *list(uint which) const { return lists + LISTS + which * slots; }
};
enum { HIT = 9, PARTS = 12 };
static_assert(sizeof(Branch) == 52);

// Room for `want` entries in a list, for each lane of a group; every lane of the group must come here.
// One lane reserves for all, because a counter takes one change per clock.
#if defined(__CUDA__) || defined(__HIP__)
static __attribute__((shared)) uint group_wants[16], group_first;
FN void group_wait() {
#if defined(__NVPTX__)
    __syncthreads();
#elif defined(__AMDGCN__)
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup");
#endif
}
FN uint reserve(uint *length, uint want, uint lane) {
    ((uchar *)group_wants)[lane] = uchar(want);
    group_wait();
    uint before = 0, all = 0;
    for (uint i = 0; i < 16; ++i) {
        uint four = group_wants[i];
        if (i == lane / 4u) before = all + (((four & ((1u << (lane & 3u) * 8u) - 1u)) * 0x01010101u) >> 24);
        all += (four * 0x01010101u) >> 24;
    }
    if (lane == 0u && all) group_first = __atomic_fetch_add(length, all, __ATOMIC_RELAXED);
    group_wait();
    return group_first + before;
}
#else
static uint reserve(uint *length, uint want, uint) { return __atomic_fetch_add(length, want, __ATOMIC_RELAXED); }
#endif

FN void push(const Queue &q, uint which, bool want, uint slot, uint lane) {
    uint at = reserve(&q.lists[which], want, lane);
    if (want) q.list(which)[at] = slot;
}

enum : uint { GUIDE = 1u << 8, OPAQUE = 1u << 9, MISSED = 1u << 10, ENDED = 1u << 11, LIT = 1u << 12 };

struct Slot {
    Path path;
    Rng rng;
    uint sample, flags;  // the flags as they were loaded
    bool ended, lit;     // no way on from here; lights to be added
};

FN void load(const Queue &q, uint slot, constant Config &cfg, uint id, Slot &s) {
    float4 a = q.at(slot, 0), b = q.at(slot, 1), c = q.at(slot, 2), d = q.at(slot, 3), e = q.at(slot, 4), f = q.at(slot, 5);
    Path &p = s.path;
    p.o = a.xyz, p.pdf = a.w, p.d = b.xyz, p.blur = b.w, p.L = c.xyz, p.travel = c.w, p.beta = d.xyz, p.seg = d.w;
    p.extinction = e.xyz;
    uint bits = s.flags = as_type<uint>(e.w);
    p.bounce = bits & 255u, p.passes = bits >> 24, p.queued = (bits >> 16) & 15u, p.splits = (bits >> 20) & 15u;
    p.guide = bits & GUIDE, p.opaque = bits & OPAQUE, p.missed = bits & MISSED;
    s.ended = bits & ENDED, s.lit = bits & LIT;
    s.rng.init(cfg.options.xy, id, 1u, uint2(as_type<uint>(f.x), as_type<uint>(f.y)));
    s.rng.next = as_type<uint>(f.z);
    uint count = as_type<uint>(f.w);
    s.rng.dim = count & 31u;
    s.rng.idx = s.sample = count >> 5;
    p.tint = 1.0f, p.albedo = p.normal = 0.0f;
    if (p.guide) p.tint = q.at(slot, 6).xyz;
}

FN void guides(const Queue &q, uint slot, Path &p) { p.albedo = q.at(slot, 7).xyz, p.normal = q.at(slot, 8).xyz; }

FN void store(const Queue &q, uint slot, const Slot &s) {
    const Path &p = s.path;
    uint bits = p.bounce | p.passes << 24 | p.queued << 16 | p.splits << 20 | (p.guide ? GUIDE : 0u) | (p.opaque ? OPAQUE : 0u)
        | (p.missed ? MISSED : 0u) | (s.ended ? ENDED : 0u) | (s.lit ? LIT : 0u);
    q.at(slot, 0) = float4(p.o, p.pdf), q.at(slot, 1) = float4(p.d, p.blur), q.at(slot, 2) = float4(p.L, p.travel);
    q.at(slot, 3) = float4(p.beta, p.seg), q.at(slot, 4) = float4(p.extinction, as_type<float>(bits));
    q.at(slot, 5) = float4(as_type<float>(uint(s.rng.state)), as_type<float>(uint(s.rng.state >> 32)), as_type<float>(s.rng.next),
                           as_type<float>(s.sample << 5 | s.rng.dim));
    if (p.guide) q.at(slot, 6) = float4(p.tint, 0.0f);
    else if (s.flags & GUIDE) q.at(slot, 7) = float4(p.albedo, 0.0f), q.at(slot, 8) = float4(p.normal, 0.0f);
}

// What is left of trace_path and of the sample loop of trace_pixels. False when the pixel is done.
FN bool go_on(const Queue &q, uint slot, constant Config &cfg, uint id, Output *outputs, Slot &s) {
    Path &p = s.path;
    s.ended = false;
    if (p.queued) {
        Branch way = q.pending[slot * 3u + p.queued - 1u];
        path_turn(p, way);
        return true;
    }
    Output sum = {};
    if (s.sample) sum = outputs[id];
    uint hits = uint(sum.normal.w);
    if (!(s.flags & GUIDE)) guides(q, slot, p);
    add_sample(p, sum, hits);
    bool more = ++s.sample < cfg.frame.z;
    sum.normal.w = float(hits);
    if (!more) sum.albedo.w = 1.0f / float(max(hits, 1u));
    outputs[id] = sum;
    return more;
}

FN void begin(constant Config &cfg, uint id, Slot &s) {
    s.rng.start(s.sample);
    camera_ray(cfg, uint2(id % cfg.frame.x, id / cfg.frame.x), float(cfg.frame.x) / float(cfg.frame.y), s.rng, s.path);
    s.flags = GUIDE;
}

// j.batch: the first pixel of the band, its pixels, which of the two lists of rays, whether it starts.
template <typename J> FN void extend(const J &j, const Queue &q, const Scene &sc, uint i, uint lane) {
    uint from = j.batch.z, slot = i, kind = LISTS;
    bool live = i < (j.batch.w ? j.batch.y : q.lists[from]);
    if (live) {
        if (!j.batch.w) slot = q.list(from)[i];
        uint id = j.batch.x + slot;
        Slot s;
        bool go = true;
        if (j.batch.w) {
            s.rng.init(j.cfg.options.xy, id, 0u, uint2(0u));
            s.sample = 0u, s.ended = s.lit = false;
            begin(j.cfg, id, s);
        } else {
            load(q, slot, j.cfg, id, s);
            if (s.lit) {
                for (uint k = 0; k < q.lights; ++k) {
                    float4 light = q.shadows[(slot * q.lights + k) * 3u + 2u];
                    if (light.w == 0.0f) s.path.L += light.xyz;
                }
                s.lit = false;
            }
            if (s.ended) {
                uint sample = s.sample;
                go = go_on(q, slot, j.cfg, id, j.outputs, s);
                if (go && s.sample != sample) begin(j.cfg, id, s);
            }
        }
        if (go) {
            Hit h;
            if (path_hit(sc, s.path, h)) {
                kind = sc.materials[h.mat].pbr.z > 0.0f ? CLEAR : SOLID;
                q.at(slot, HIT) = float4(h.p, h.t), q.at(slot, HIT + 1) = float4(h.n, as_type<float>(h.mat << 1 | uint(h.front)));
                q.at(slot, HIT + 2) = float4(h.ng, as_type<float>(h.tri));
            } else {
                kind = MORE_RAYS - from;
                s.ended = true;
                s.path.guide = false;  // the sky is what it shows
            }
            store(q, slot, s);
        }
    }
    push(q, MORE_RAYS - from, kind == MORE_RAYS - from, slot, lane);
    push(q, SOLID, kind == SOLID, slot, lane);
    push(q, CLEAR, kind == CLEAR, slot, lane);
}

// Writes the shadow rays down for bob_shadow. The fourth number of the light says whose turn it is:
// 0 is ready to be added, 1 waits for its shadow ray, 2 is nothing.
struct ShadowLater {
    float4 *to;
    uint found;
    FN void operator()(const Scene &, Path &, float3 o, float3 d, float dist, float3 light, float cap) {
        to[found * 3u] = float4(o, dist), to[found * 3u + 1u] = float4(d, cap), to[found * 3u + 2u] = float4(light, 1.0f);
        ++found;
    }
};

template <typename J> FN void shade(const J &j, const Queue &q, const Scene &sc, uint i, uint lane, bool clear) {
    uint which = clear ? CLEAR : SOLID, slot = 0, found = 0;
    bool live = i < q.lists[which];
    if (live) {
        slot = q.list(which)[i];
        Slot s;
        load(q, slot, j.cfg, j.batch.x + slot, s);
        float4 a = q.at(slot, HIT), b = q.at(slot, HIT + 1), c = q.at(slot, HIT + 2);
        Hit h;
        h.p = a.xyz, h.t = a.w, h.n = b.xyz, h.ng = c.xyz, h.tri = as_type<uint>(c.w);
        h.mat = as_type<uint>(b.w) >> 1, h.front = as_type<uint>(b.w) & 1u;
        ShadowLater later = {q.shadows + slot * q.lights * 3u, 0u};
        uint queued = s.path.queued;
        s.ended = !path_shade(sc, s.path, h, s.rng, later, clear);
        if (clear && s.path.queued > queued) q.pending[slot * 3u + queued] = s.path.split;
        found = later.found;
        s.lit = found > 0u;
        for (uint k = found; found && k < q.lights; ++k) later.to[k * 3u + 2u].w = 2.0f;
        store(q, slot, s);
    }
    push(q, MORE_RAYS - j.batch.z, live, slot, lane);
    uint at = reserve(&q.lists[SHADOWS], found, lane);
    for (uint k = 0; k < found; ++k) q.list(SHADOWS)[at + k] = slot * q.lights + k;
}

FN void shadow(const Queue &q, const Scene &sc, uint i) {
    if (i >= q.lists[SHADOWS]) return;
    float4 *r = q.shadows + q.list(SHADOWS)[i] * 3u;
    float4 a = r[0], b = r[1], light = r[2];
    float3 tr = visibility(sc, a.xyz, b.xyz, a.w);
    r[2] = max3(tr) > 0.0f ? float4(limit_energy(light.xyz * tr, b.w), 0.0f) : float4(2.0f);
}
