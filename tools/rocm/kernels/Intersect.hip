// Software BVH traversal over the single-precision triangles uploaded by gpu.rs.
// The infinite ground stays analytic so that huge planes do not diminish
// precision in small scenes.
#pragma once
#include "Shared.hip"
#include "BSDF.hip"
#include "Materials.hip"
#include "Lights.hip"

struct Scene {
    const Config* cfg;
    const float4* vertices;
    const Attr* attrs;
    const float4* edges;
    const RawMat* materials;
    const Light* lights;
    const Emitter* emitters;
    const ImageInfo* info;
    const float4* pixels;
    const BvhNode* nodes;
    const u32* order;
};

struct Hit {
    F3 p, n, ng;
    float t;
    u32 mat;
    bool front;
};

struct TriHit {
    float t;
    u32 tri;
    float u, v;
};

BOB_DEV float epsilon_at(F3 p) { return 1e-5f * (1.0f + length(p)); }

BOB_DEV float floor_distance(const Config& cfg, F3 o, F3 d, float maxT) {
    if (cfg.counts.x != 0xffffffffu && fabsf(d.z) > 1e-12f) {
        float t = (cfg.params.x - o.z) / d.z;
        if (t > 1e-7f && t < maxT) return t;
    }
    return maxT;
}

BOB_DEV F3 geometric_normal(const Scene& sc, u32 tri) {
    const float4* v = sc.vertices + 3u * tri;
    return unit(cross(xyz(v[1]) - xyz(v[0]), xyz(v[2]) - xyz(v[0])));
}

BOB_DEV bool slab(float o, float d, float lo, float hi, float& tmin, float& tmax) {
    if (fabsf(d) < 1e-30f) return o >= lo && o <= hi;
    float inv = 1.0f / d;
    float t0 = (lo - o) * inv;
    float t1 = (hi - o) * inv;
    if (t0 > t1) { float s = t0; t0 = t1; t1 = s; }
    tmin = fmaxf(tmin, t0);
    tmax = fminf(tmax, t1);
    return tmin <= tmax;
}

BOB_DEV bool hit_tri(const Scene& sc, u32 tri, F3 o, F3 d, float tmin, float tmax, TriHit& h) {
    const float4* vt = sc.vertices + 3u * tri;
    F3 p0 = xyz(vt[0]);
    F3 e1 = xyz(vt[1]) - p0;
    F3 e2 = xyz(vt[2]) - p0;
    F3 pv = cross(d, e2);
    float det = dot(e1, pv);
    if (fabsf(det) < 1e-14f) return false;
    float inv = 1.0f / det;
    F3 tv = o - p0;
    float u = dot(tv, pv) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    F3 qv = cross(tv, e1);
    float w = dot(d, qv) * inv;
    if (w < 0.0f || u + w > 1.0f) return false;
    float t = dot(e2, qv) * inv;
    if (!(t > tmin && t < tmax)) return false;
    h.t = t;
    h.tri = tri;
    h.u = u;
    h.v = w;
    return true;
}

BOB_DEV bool closest_hit(const Scene& sc, F3 o, F3 d, float tmin, float tmax, TriHit& out) {
    if (sc.cfg->counts.w == 0u) return false;
    u32 stack[64];
    int sp = 0;
    stack[sp++] = 0u;
    float best = tmax;
    bool found = false;
    TriHit hit;
    while (sp > 0) {
        const BvhNode& node = sc.nodes[stack[--sp]];
        float nlo = tmin, nhi = best;
        if (!slab(o.x, d.x, node.lo.x, node.hi.x, nlo, nhi)) continue;
        if (!slab(o.y, d.y, node.lo.y, node.hi.y, nlo, nhi)) continue;
        if (!slab(o.z, d.z, node.lo.z, node.hi.z, nlo, nhi)) continue;
        u32 count = node.meta.z;
        if (count > 0u) {
            u32 first = node.meta.x;
            for (u32 k = 0; k < count; ++k) {
                u32 tri = sc.order[first + k];
                if (hit_tri(sc, tri, o, d, tmin, best, hit)) {
                    best = hit.t;
                    out = hit;
                    found = true;
                }
            }
        } else if (sp <= 62) {
            stack[sp++] = node.meta.x;
            stack[sp++] = node.meta.y;
        }
    }
    return found;
}

BOB_DEV bool surface(const Scene& sc, F3 o, F3 d, float maxT, Hit& s) {
    float floorT = floor_distance(*sc.cfg, o, d, maxT);
    TriHit h;
    float limit = fminf(floorT, maxT);
    if (sc.cfg->counts.w > 0u && limit > 1e-7f && closest_hit(sc, o, d, 1e-7f, limit, h)) {
        u32 tri = h.tri;
        const Attr& at = sc.attrs[tri];
        float w = 1.0f - h.u - h.v;
        F3 ng = geometric_normal(sc, tri);
        F3 n = unit(xyz(at.n0) * w + xyz(at.n1) * h.u + xyz(at.n2) * h.v);
        s.mat = __float_as_uint(at.n0.w);
        u32 edge = __float_as_uint(at.n1.w);
        if (edge != 0xffffffffu) {
            float radius = sc.materials[s.mat].fx.x;
            const float4* v = sc.vertices + 3u * tri;
            F3 p0 = xyz(v[0]);
            F3 e1 = xyz(v[1]) - p0, e2 = xyz(v[2]) - p0;
            float sides[3] = {length(e2 - e1), length(e2), length(e1)};
            float bs[3] = {w, h.u, h.v};
            float crl = length(cross(e1, e2));
            for (u32 k = 0; k < 3; ++k) {
                F3 nb = xyz(sc.edges[3u * edge + k]);
                float dist = bs[k] * crl / fmaxf(sides[k], 1e-30f);
                if (dist < radius && dot(nb, nb) > 0.0f)
                    n = mix(n, nb, 0.5f - 0.5f * dist / radius);
            }
            n = unit(n);
        }
        s.t = h.t;
        s.p = o + d * s.t;
        s.front = dot(ng, d) < 0.0f;
        s.ng = s.front ? ng : -ng;
        if (dot(n, s.ng) < 0.0f) n = -n;
        float cv = -dot(n, d);
        s.n = cv < 0.02f ? unit(n - d * (0.02f - cv)) : n;
        return true;
    }
    if (floorT >= maxT) return false;
    s.p = o + d * floorT;
    s.t = floorT;
    s.front = d.z < 0.0f;
    s.n = s.ng = F3(0.0f, 0.0f, s.front ? 1.0f : -1.0f);
    s.mat = sc.cfg->counts.x;
    return true;
}

// Opaque scenes only need one any-hit query. Otherwise follow consecutive
// hits to account for cutouts and the Fresnel loss through glass.
BOB_DEV F3 visibility(const Scene& sc, F3 o, F3 d, float maxT) {
    if (floor_distance(*sc.cfg, o, d, maxT) < maxT) {
        const RawMat& gm = sc.materials[sc.cfg->counts.x];
        if (gm.color.w >= 1.0f && (gm.pbr.z <= 0.0f || gm.pbr.x >= 1.0f)) return F3(0.0f);
    }
    if (sc.cfg->counts.w == 0u) return F3(1.0f);
    bool opaque = sc.cfg->options.z != 0u;
    F3 tr(1.0f);
    float lo = 1e-7f;
    // Every query advances beyond the last hit. A ray can meet at most
    // one surface per triangle, even through many layers of cutout glass.
    for (u32 i = 0; i < sc.cfg->counts.w && lo < maxT; ++i) {
        TriHit h;
        if (!closest_hit(sc, o, d, lo, maxT, h)) return tr;
        if (opaque) return F3(0.0f);
        u32 tri = h.tri;
        const RawMat& m = sc.materials[__float_as_uint(sc.attrs[tri].n0.w)];
        float alpha = saturate(m.color.w);
        float tm = alpha * saturate(m.pbr.z) * (1.0f - saturate(m.pbr.x));
        if (alpha >= 1.0f && tm <= 0.0f) return F3(0.0f);
        float c = dot(geometric_normal(sc, tri), d);
        bool front = c < 0.0f;
        float ior = fmaxf(1.0001f, m.pbr.w);
        // A medium with an absorption depth is taken to hold the ray's start: Fresnel at the
        // angle outside, so sunlight past the critical angle still reaches a pond bed.
        float fr = fresnel_dielectric(fabsf(c), (front || m.finish.w > 0.0f) ? ior : 1.0f / ior);
        F3 tint(1.0f);
        if (m.finish.w > 0.0f) {
            if (!front) tint = vpow(vmax(xyz(m.color), 1e-4f), h.t / m.finish.w);
        } else if (front) {
            tint = xyz(m.color);
        }
        tr *= (1.0f - alpha) + tint * (tm * (1.0f - fr));
        if (max3(tr) < 1e-3f) return F3(0.0f);
        lo = __uint_as_float(__float_as_uint(h.t) + 1u); // next positive float
    }
    return tr;
}
