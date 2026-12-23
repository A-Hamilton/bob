// Port of Bob's opaque scattering and dielectric sampling (src/render.rt).
// Directions both point away from the surface. eval_opaque includes |n.wi|.
#pragma once
#include "Shared.hip"

BOB_DEV F3 cosine_sample(F3 n, float r1, float r2) {
    F3 t, b;
    onb(n, t, b);
    float phi = 2.0f * BOB_PI * r1;
    return unit(sqrtf(r2) * (t * cosf(phi) + b * sinf(phi)) + n * sqrtf(fmaxf(1.0f - r2, 0.0f)));
}

BOB_DEV float fresnel_dielectric(float cos_i, float eta) {
    // eta = index of transmission / index of incidence.
    float c = saturate(cos_i);
    float st2 = (1.0f - c * c) / (eta * eta);
    if (st2 >= 1.0f) return 1.0f;
    float ct = sqrtf(1.0f - st2);
    float rs = (c - eta * ct) / (c + eta * ct);
    float rp = (eta * c - ct) / (eta * c + ct);
    return 0.5f * (rs * rs + rp * rp);
}

// Draw a microfacet normal for rough dielectric transmission. Keeping sin and
// cos unnormalized until the last step preserves very small angular deviations.
BOB_DEV F3 ggx_sample_h(F3 n, float a, float r1, float r2) {
    F3 t, b;
    onb(n, t, b);
    float phi = 2.0f * BOB_PI * r1;
    return unit((a * sqrtf(r2)) * (t * cosf(phi) + b * sinf(phi)) + n * sqrtf(fmaxf(1.0f - r2, 0.0f)));
}

BOB_DEV float bsdf_pow5(float x) {
    float s = x * x;
    return s * s * x;
}

// Use the cross product for sin² rather than 1 - cos², which rounds to
// zero near the highlight on a highly polished surface at float precision.
BOB_DEV float ggx_d(F3 n, F3 h, float a) {
    F3 v = cross(n, h);
    float ac = a * dot(n, h);
    float d = dot(v, v) + ac * ac;
    return (a * a) / (BOB_PI * d * d + 1e-30f);
}

BOB_DEV float smith_g1(float nv, float a) {
    float a2 = a * a;
    return (2.0f * nv) / (nv + sqrtf(a2 + (1.0f - a2) * nv * nv));
}

// Gulbrandsen's mapping from normal reflectivity and grazing tint to complex
// IOR, followed by unpolarized conductor Fresnel in the three RGB channels.
BOB_DEV F3 fresnel_metal(float c, F3 reflectivity, F3 g) {
    F3 r = clamp3(reflectivity, 0.0f, 0.99f);
    F3 sr = vsqrt(r);
    F3 one(1.0f);
    F3 n = g * (one - r) / (one + r) + (one - g) * (one + sr) / (one - sr);
    F3 k2 = vmax(((n + 1.0f) * (n + 1.0f) * r - (n - 1.0f) * (n - 1.0f)) / (one - r), 0.0f);
    float c2 = c * c, s2 = 1.0f - c2;
    F3 t0 = n * n - k2 - s2;
    F3 ab = vsqrt(t0 * t0 + 4.0f * n * n * k2);
    F3 a = vsqrt(vmax(0.5f * (ab + t0), 0.0f));
    F3 t1 = ab + c2, t2 = 2.0f * a * c;
    F3 rs = (t1 - t2) / vmax(t1 + t2, 1e-30f);
    F3 t3 = c2 * ab + s2 * s2, t4 = t2 * s2;
    return 0.5f * rs * (one + (t3 - t4) / vmax(t3 + t4, 1e-30f));
}

BOB_DEV void brush_frame(F3 n, F3& t, F3& b) {
    F3 c = F3(-n.y, n.x, 0.0f);
    c.x += 0.3f * fmaxf(1.0f - length(c) * 5.0f, 0.0f);
    c = c - n * dot(c, n);
    if (dot(c, c) < 1e-16f) {
        onb(n, t, b);
        return;
    }
    t = unit(c);
    b = cross(n, t);
}

// D(h), G1(v) for a brushed surface. The two roughnesses are measured
// across and along the grooves respectively.
BOB_DEV F2 aniso_dg(F3 n, F3 h, F3 v, float a, float asp) {
    F3 t, b;
    brush_frame(n, t, b);
    float ax = fminf(a / asp, 1.0f), ay = a * asp;
    F3 hh = F3(dot(h, t) / ax, dot(h, b) / ay, dot(n, h));
    float k = dot(hh, hh);
    F3 vv = F3(dot(v, t) * ax, dot(v, b) * ay, fmaxf(dot(n, v), 0.0f));
    return F2(1.0f / (BOB_PI * ax * ay * k * k + 1e-30f), 2.0f * vv.z / fmaxf(vv.z + length(vv), 1e-30f));
}

BOB_DEV F3 eval_opaque(const Mat& m, F3 n, F3 wo, F3 wi) {
    float nl = dot(n, wi), nv = dot(n, wo);
    if (nl <= 0.0f || nv <= 0.0f) return F3(0.0f);
    if (m.lam) return m.base * (nl / BOB_PI);

    F3 h = unit(wo + wi);
    float vh = saturate(dot(wo, h));
    float a = m.rough * m.rough;
    F3 one(1.0f);
    F3 f0 = mix(F3(0.04f), m.base, m.metallic);
    float fw = bsdf_pow5(1.0f - vh), fc = 0.04f + 0.96f * fw;
    F3 f = mix(f0, one, fw);
    if (m.metallic > 0.0f && max3(m.edge) > 0.0f) {
        f = mix(F3(fc), fresnel_metal(vh, m.base, m.edge), m.metallic);
    }

    float dg;
    if (m.asp < 1.0f) {
        F2 dg0 = aniso_dg(n, h, wo, a, m.asp);
        dg = dg0.x * dg0.y * aniso_dg(n, h, wi, a, m.asp).y;
    } else {
        dg = ggx_d(n, h, a) * smith_g1(nl, a) * smith_g1(nv, a);
    }
    float inv = 1.0f / (4.0f * nv * nl + 1e-12f);
    F3 spec = f * (dg * inv);
    if (m.metallic > 0.0f) {
        // Turquin multiple-scattering compensation for rough metals.
        float r = m.rough;
        F3 q = F3(2.297f, -4.639f, 2.77f)
             + nv * (F3(-5.805f, 16.53f, -10.374f) + nv * F3(2.597f, -8.45f, 5.775f));
        float e = clampf(1.0f - r * r * (q.x + r * (q.y + r * q.z)), 0.25f, 1.0f);
        spec *= 1.0f + f0 * (1.0f / e - 1.0f);
    }
    F3 kd = (one - f) * (1.0f - m.metallic);
    F3 diff = m.base * (kd + fw * m.sheen) / BOB_PI;
    F3 result = (diff + spec) * nl;
    if (m.clearcoat > 0.0f) {
        float ac = m.cc_a;
        float dgc = ggx_d(n, h, ac) * smith_g1(nl, ac) * smith_g1(nv, ac);
        result = result * (1.0f - fc * m.clearcoat) + m.clearcoat * fc * dgc * inv * nl;
    }
    return result;
}

// Diffuse, specular and clearcoat sampling probabilities.
BOB_DEV F3 lobe_probs(const Mat& m, float nv) {
    if (m.lam) return F3(1.0f, 0.0f, 0.0f);
    float f0 = lum(mix(F3(0.04f), m.base, m.metallic));
    float fw = bsdf_pow5(1.0f - saturate(nv));
    float ws = f0 + (1.0f - f0) * fw;
    float wd = (1.0f - m.metallic) * lum(m.base);
    float wc = m.clearcoat * (0.04f + 0.96f * fw);
    float inv = 1.0f / (ws + wd + wc + 1e-6f);
    float ps = clampf(ws * inv, 0.1f, 0.95f);
    float pc = m.clearcoat > 0.0f ? clampf(wc * inv, 0.05f, 0.5f) : 0.0f;
    return F3(fmaxf(1.0f - ps - pc, 0.0f), ps, pc);
}

BOB_DEV float pdf_opaque(const Mat& m, F3 n, F3 wo, F3 wi, F3 lp) {
    float nl = dot(n, wi);
    if (nl <= 0.0f) return 0.0f;
    if (m.lam) return nl / BOB_PI;
    F3 h = unit(wo + wi);
    float a = m.rough * m.rough;
    float nv = fmaxf(dot(n, wo), 1e-6f);
    float dg;
    if (m.asp < 1.0f) {
        F2 pair = aniso_dg(n, h, wo, a, m.asp);
        dg = pair.x * pair.y;
    } else {
        dg = ggx_d(n, h, a) * smith_g1(nv, a);
    }
    float p = lp.y * dg;
    if (lp.z > 0.0f) p += lp.z * ggx_d(n, h, m.cc_a) * smith_g1(nv, m.cc_a);
    return lp.x * nl / BOB_PI + p / (4.0f * nv);
}

// Heitz 2018. Sample visible GGX normals in stretched view space and reflect
// the incoming ray, using the same brush frame as the density evaluation.
BOB_DEV F3 sample_specular(const Mat& m, F3 n, F3 wo, bool coat, float u1, float u2) {
    F3 t, b;
    float ax = coat ? m.cc_a : m.rough * m.rough;
    float ay = ax;
    if (!coat && m.asp < 1.0f) {
        brush_frame(n, t, b);
        ax = fminf(ax / m.asp, 1.0f);
        ay *= m.asp;
    } else {
        onb(n, t, b);
    }
    F3 vh = unit(F3(ax * dot(wo, t), ay * dot(wo, b), fmaxf(dot(n, wo), 1e-6f)));
    float l2 = vh.x * vh.x + vh.y * vh.y;
    F3 t1 = l2 > 0.0f ? F3(-vh.y, vh.x, 0.0f) * rsqrtf(l2) : F3(1.0f, 0.0f, 0.0f);
    F3 t2 = cross(vh, t1);
    float r = sqrtf(u1), phi = 2.0f * BOB_PI * u2;
    float p1 = r * cosf(phi);
    float s = 0.5f * (1.0f + vh.z);
    float p2 = mixf(sqrtf(fmaxf(1.0f - p1 * p1, 0.0f)), r * sinf(phi), s);
    F3 nh = t1 * p1 + t2 * p2 + vh * sqrtf(fmaxf(1.0f - p1 * p1 - p2 * p2, 0.0f));
    F3 h = unit(t * (ax * nh.x) + b * (ay * nh.y) + n * fmaxf(nh.z, 0.0f));
    return unit(h * (2.0f * dot(wo, h)) - wo);
}

BOB_DEV float power_heuristic(float a, float b) {
    // The densities of distant mesh emitters can overflow when squared.
    float scale = fmaxf(a, b);
    if (scale <= 0.0f) return 1.0f;
    float x = a / scale, y = b / scale;
    return x * x / (x * x + y * y);
}
