// Software BVH traversal over the single-precision triangles uploaded by gpu.rs.
// Triangles are stored as (p0, e1, e2) so ray tests need no vector subtractions.
// The infinite ground stays analytic so that huge planes do not diminish
// precision in small scenes.
#pragma once
#include "Shared.hip"
#include "BSDF.hip"
#include "Materials.hip"
#include "Lights.hip"

struct Scene {
    const Config* cfg;
    const float4* vertices; // per triangle: p0, e1, e2
    const Attr* attrs;
    const float4* edges;
    const RawMat* materials;
    const Light* lights;
    const Emitter* emitters;
    const ImageInfo* info;
    const float4* pixels;
    const BvhNode* nodes;
};

struct Hit {
    F3 p, n, ng;
    float t;
    u32 mat;
    bool front;
};

struct TriHit {
    float t;
    u32 tri; // leaf slot in the BVH-ordered vertex and attribute arrays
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
    return unit(cross(xyz(v[1]), xyz(v[2])));
}

// Finite inverse direction: zero components become a huge finite value instead of infinity,
// so rays exactly on a slab boundary do not produce NaNs.
BOB_DEV float safe_inv(float d) {
    return fabsf(d) < 1e-20f ? copysignf(1e20f, d) : 1.0f / d;
}

BOB_DEV bool ray_box(float lx, float ly, float lz, float hx, float hy, float hz,
                     F3 o, F3 inv, float tmin, float tmax, float& entry) {
    float t0 = (lx - o.x) * inv.x;
    float t1 = (hx - o.x) * inv.x;
    float tn = fminf(t0, t1), tf = fmaxf(t0, t1);
    t0 = (ly - o.y) * inv.y;
    t1 = (hy - o.y) * inv.y;
    tn = fmaxf(tn, fminf(t0, t1));
    tf = fminf(tf, fmaxf(t0, t1));
    t0 = (lz - o.z) * inv.z;
    t1 = (hz - o.z) * inv.z;
    tn = fmaxf(tn, fminf(t0, t1));
    tf = fminf(tf, fmaxf(t0, t1));
    entry = fmaxf(tn, tmin);
    return entry <= tmax && tf >= entry;
}

BOB_DEV bool hit_tri(const Scene& sc, u32 slot, F3 o, F3 d, float tmin, float tmax, TriHit& h) {
    const float4* vt = sc.vertices + 3u * slot;
    F3 p0 = xyz(vt[0]);
    F3 e1 = xyz(vt[1]);
    F3 e2 = xyz(vt[2]);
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
    h.tri = slot;
    h.u = u;
    h.v = w;
    return true;
}

BOB_DEV bool closest_hit(const Scene& sc, F3 o, F3 d, float tmin, float tmax, TriHit& out) {
    if (sc.cfg->counts.w == 0u) return false;
    F3 inv(safe_inv(d.x), safe_inv(d.y), safe_inv(d.z));
    u64 sstack[BOB_STACK]; // low 32 bits: node index, high 32 bits: entry distance bits
    float best = tmax;
    bool found = false;
    TriHit hit;
    const BvhNode& root = sc.nodes[0];
    int sp = 0;
    float tl, tr;
    bool hl = ray_box(root.c0lo[0], root.c0lo[1], root.c0lo[2], root.c0hi[0], root.c0hi[1], root.c0hi[2], o, inv, tmin, best, tl);
    bool hr = ray_box(root.c1lo[0], root.c1lo[1], root.c1lo[2], root.c1hi[0], root.c1hi[1], root.c1hi[2], o, inv, tmin, best, tr);
    if (hl && hr) {
        if (tl <= tr) {
            sstack[0] = (u64(__float_as_uint(tr)) << 32) | u64(root.meta.y);
            sstack[1] = (u64(__float_as_uint(tl)) << 32) | u64(root.meta.x);
        } else {
            sstack[0] = (u64(__float_as_uint(tl)) << 32) | u64(root.meta.x);
            sstack[1] = (u64(__float_as_uint(tr)) << 32) | u64(root.meta.y);
        }
        sp = 2;
    } else if (hl) {
        sstack[0] = (u64(__float_as_uint(tl)) << 32) | u64(root.meta.x);
        sp = 1;
    } else if (hr) {
        sstack[0] = (u64(__float_as_uint(tr)) << 32) | u64(root.meta.y);
        sp = 1;
    }
    while (sp > 0) {
        u64 e = sstack[--sp];
        if (__uint_as_float(u32(e >> 32)) >= best) continue;
        const BvhNode& node = sc.nodes[u32(e)];
        u32 count = node.meta.z;
        if (count > 0u) {
            u32 first = node.meta.x;
            for (u32 k = 0; k < count; ++k) {
                if (hit_tri(sc, first + k, o, d, tmin, best, hit)) {
                    best = hit.t;
                    out = hit;
                    found = true;
                }
            }
        } else {
            // Push the farther child first so the nearer one is popped first.
            float cl, cr;
            bool hcl = ray_box(node.c0lo[0], node.c0lo[1], node.c0lo[2], node.c0hi[0], node.c0hi[1], node.c0hi[2], o, inv, tmin, best, cl);
            bool hcr = ray_box(node.c1lo[0], node.c1lo[1], node.c1lo[2], node.c1hi[0], node.c1hi[1], node.c1hi[2], o, inv, tmin, best, cr);
            if (hcl && hcr) {
                if (sp < BOB_STACK - 2) {
                    if (cl <= cr) {
                        sstack[sp] = (u64(__float_as_uint(cr)) << 32) | u64(node.meta.y);
                        sstack[sp + 1] = (u64(__float_as_uint(cl)) << 32) | u64(node.meta.x);
                    } else {
                        sstack[sp] = (u64(__float_as_uint(cl)) << 32) | u64(node.meta.x);
                        sstack[sp + 1] = (u64(__float_as_uint(cr)) << 32) | u64(node.meta.y);
                    }
                    sp += 2;
                }
            } else if (hcl) {
                if (sp < BOB_STACK) sstack[sp++] = (u64(__float_as_uint(cl)) << 32) | u64(node.meta.x);
            } else if (hcr) {
                if (sp < BOB_STACK) sstack[sp++] = (u64(__float_as_uint(cr)) << 32) | u64(node.meta.y);
            }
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
            F3 e1 = xyz(v[1]), e2 = xyz(v[2]);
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

// Shadow-ray transmittance in one BVH walk: stop at the first opaque hit, otherwise multiply
// each see-through surface's pass-through (alpha, transmission, Fresnel, absorption) into tr.
// The product is order-free, as in the CPU's shadow traversal.
BOB_DEV F3 visibility(const Scene& sc, F3 o, F3 d, float maxT) {
    if (floor_distance(*sc.cfg, o, d, maxT) < maxT) {
        const RawMat& gm = sc.materials[sc.cfg->counts.x];
        if (gm.color.w >= 1.0f && (gm.pbr.z <= 0.0f || gm.pbr.x >= 1.0f)) return F3(0.0f);
    }
    if (sc.cfg->counts.w == 0u) return F3(1.0f);
    const bool opaque_scene = sc.cfg->options.z != 0u;
    F3 inv(safe_inv(d.x), safe_inv(d.y), safe_inv(d.z));
    u64 sstack[BOB_STACK]; // low 32 bits: node index, high 32 bits: entry distance bits
    int sp = 0;
    const float tmin = 1e-7f;
    TriHit hit;
    const BvhNode& root = sc.nodes[0];
    F3 tr(1.0f);
    float tl, trr;
    {
        bool hl = ray_box(root.c0lo[0], root.c0lo[1], root.c0lo[2], root.c0hi[0], root.c0hi[1], root.c0hi[2], o, inv, tmin, maxT, tl);
        bool hr = ray_box(root.c1lo[0], root.c1lo[1], root.c1lo[2], root.c1hi[0], root.c1hi[1], root.c1hi[2], o, inv, tmin, maxT, trr);
        if (hl && hr) {
            if (tl <= trr) {
                sstack[sp++] = (u64(__float_as_uint(trr)) << 32) | u64(root.meta.y);
                sstack[sp++] = (u64(__float_as_uint(tl)) << 32) | u64(root.meta.x);
            } else {
                sstack[sp++] = (u64(__float_as_uint(tl)) << 32) | u64(root.meta.x);
                sstack[sp++] = (u64(__float_as_uint(trr)) << 32) | u64(root.meta.y);
            }
        } else if (hl) {
            sstack[sp++] = (u64(__float_as_uint(tl)) << 32) | u64(root.meta.x);
        } else if (hr) {
            sstack[sp++] = (u64(__float_as_uint(trr)) << 32) | u64(root.meta.y);
        }
    }
    while (sp > 0) {
        u64 e = sstack[--sp];
        if (__uint_as_float(u32(e >> 32)) >= maxT) continue;
        const BvhNode& node = sc.nodes[u32(e)];
        u32 count = node.meta.z;
        if (count > 0u) {
            u32 first = node.meta.x;
            for (u32 k = 0; k < count; ++k) {
                if (hit_tri(sc, first + k, o, d, tmin, maxT, hit)) {
                    if (opaque_scene) return F3(0.0f);
                    const RawMat& m = sc.materials[__float_as_uint(sc.attrs[hit.tri].n0.w)];
                    float alpha = saturate(m.color.w);
                    float tm = alpha * saturate(m.pbr.z) * (1.0f - saturate(m.pbr.x));
                    if (alpha >= 1.0f && tm <= 0.0f) return F3(0.0f);
                    float c = dot(geometric_normal(sc, hit.tri), d);
                    bool front = c < 0.0f;
                    float ior = fmaxf(1.0001f, m.pbr.w);
                    // A medium with an absorption depth is taken to hold the ray's start: Fresnel
                    // at the angle outside, so sunlight past the critical angle reaches a pond bed.
                    float fr = fresnel_dielectric(fabsf(c), (front || m.finish.w > 0.0f) ? ior : 1.0f / ior);
                    F3 tint(1.0f);
                    if (m.finish.w > 0.0f) {
                        if (!front) tint = vpow(vmax(xyz(m.color), 1e-4f), hit.t / m.finish.w);
                    } else if (front) {
                        tint = xyz(m.color);
                    }
                    tr *= (1.0f - alpha) + tint * (tm * (1.0f - fr));
                    if (max3(tr) < 1e-3f) return F3(0.0f);
                }
            }
        } else {
            float cl, cr;
            bool hcl = ray_box(node.c0lo[0], node.c0lo[1], node.c0lo[2], node.c0hi[0], node.c0hi[1], node.c0hi[2], o, inv, tmin, maxT, cl);
            bool hcr = ray_box(node.c1lo[0], node.c1lo[1], node.c1lo[2], node.c1hi[0], node.c1hi[1], node.c1hi[2], o, inv, tmin, maxT, cr);
            if (hcl && hcr) {
                if (sp < BOB_STACK - 2) {
                    if (cl <= cr) {
                        sstack[sp++] = (u64(__float_as_uint(cr)) << 32) | u64(node.meta.y);
                        sstack[sp++] = (u64(__float_as_uint(cl)) << 32) | u64(node.meta.x);
                    } else {
                        sstack[sp++] = (u64(__float_as_uint(cl)) << 32) | u64(node.meta.x);
                        sstack[sp++] = (u64(__float_as_uint(cr)) << 32) | u64(node.meta.y);
                    }
                }
            } else if (hcl) {
                if (sp < BOB_STACK) sstack[sp++] = (u64(__float_as_uint(cl)) << 32) | u64(node.meta.x);
            } else if (hcr) {
                if (sp < BOB_STACK) sstack[sp++] = (u64(__float_as_uint(cr)) << 32) | u64(node.meta.y);
            }
        }
    }
    return tr;
}
