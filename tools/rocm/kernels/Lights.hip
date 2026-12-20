// Port of Bob's analytic lights, sky and environment sampling (src/render.rt).
// LightSample.radiance already includes division by the solid-angle density.
// A zero density marks a delta light. A zero distance rejects the sample.
#pragma once
#include "Shared.hip"
#include "Random.hip"

// In Bob the sun's radius field is its angular diameter in degrees. Evaluate
// 1-cos(half-angle) without subtracting nearly equal floats for small disks.
BOB_DEV float sun_cap(const Light& l) {
    float s = sinf(fminf(180.0f, l.tangent.w) * (BOB_PI / 720.0f));
    float cap = 2.0f * s * s;
    return cap * (2.0f * BOB_PI) > 1e-9f ? cap : 0.0f;
}

BOB_DEV LightSample sample_light(const Light& l, F3 p, Rng& rng) {
    u32 kind = u32(l.pos.w);
    if (kind == 3u) {
        float cap = sun_cap(l);
        float q = rng.f() * cap;
        float r = sqrtf(fmaxf(0.0f, q * (2.0f - q)));
        float phi = 2.0f * BOB_PI * rng.f();
        F3 wi = unit(r * (xyz(l.tangent) * cosf(phi) + xyz(l.bitangent) * sinf(phi))
                     - xyz(l.dir) * (1.0f - q));
        float pdf = cap > 0.0f ? 1.0f / (2.0f * BOB_PI * cap) : 0.0f;
        LightSample ls;
        ls.wi = wi; ls.dist = 1e30f; ls.radiance = xyz(l.color) * l.color.w; ls.pdf = pdf;
        return ls;
    }
    if (kind == 2u) {
        float size = l.dir.w;
        float u = (rng.f() - 0.5f) * size;
        float v = (rng.f() - 0.5f) * size;
        F3 d = (xyz(l.pos) - p) + xyz(l.tangent) * u + xyz(l.bitangent) * v;
        float dist2 = dot(d, d);
        if (dist2 < 1e-18f) { LightSample bad = {}; bad.dist = 0.0f; return bad; }
        float dist = sqrtf(dist2);
        F3 wi = d / dist;
        float cosine = -dot(wi, xyz(l.dir));
        if (cosine <= 1e-6f) { LightSample bad = {}; bad.dist = 0.0f; return bad; }
        float pdf = dist2 / (cosine * size * size);
        LightSample ls;
        ls.wi = wi; ls.dist = dist * (1.0f - 1e-6f) - 1e-6f;
        ls.radiance = xyz(l.le) / pdf; ls.pdf = pdf;
        return ls;
    }

    // Only consume the two point-source samples when soft shadows are requested.
    F3 d = xyz(l.pos) - p;
    if (l.tangent.w > 0.0f) {
        float z = 2.0f * rng.f() - 1.0f;
        float phi = 2.0f * BOB_PI * rng.f();
        float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
        d += l.tangent.w * F3(r * cosf(phi), r * sinf(phi), z);
    }
    float dist2 = fmaxf(dot(d, d), 1e-8f);
    float dist = sqrtf(dist2);
    F3 wi = d / dist;
    float intensity = l.color.w / (4.0f * BOB_PI * dist2);
    if (kind == 1u) {
        float ca = -dot(wi, xyz(l.dir));
        if (ca <= l.cone.x) { LightSample bad = {}; bad.dist = 0.0f; return bad; }
        float s = saturate((ca - l.cone.x) / fmaxf(l.cone.y - l.cone.x, 1e-6f));
        intensity *= s * s * (3.0f - 2.0f * s);
    }
    LightSample ls;
    ls.wi = wi; ls.dist = dist - 1e-4f; ls.radiance = xyz(l.color) * intensity; ls.pdf = 0.0f;
    return ls;
}

// For MIS when a BSDF ray hits a source, return the competing light PDF.
// The radiance is in l.le.xyz and the caller handles camera visibility.
BOB_DEV float hit_light(const Light& l, F3 o, F3 d, float tmax, float seg_t) {
    u32 kind = u32(l.pos.w);
    if (kind == 2u) {
        float dn = dot(d, xyz(l.dir));
        if (dn >= -1e-9f) return 0.0f;
        F3 toLight = xyz(l.pos) - o;
        float t = dot(toLight, xyz(l.dir)) / dn;
        if (t <= 1e-6f || t >= tmax) return 0.0f;
        F3 q = d * t - toLight;
        float size = l.dir.w;
        if (fabsf(dot(q, xyz(l.tangent))) > 0.5f * size ||
            fabsf(dot(q, xyz(l.bitangent))) > 0.5f * size) return 0.0f;
        float dist = t + seg_t;
        return dist * dist / (-dn * size * size);
    }
    if (kind == 3u && tmax >= 1e29f) {
        float cap = sun_cap(l);
        F3 delta = d + xyz(l.dir);
        if (dot(delta, delta) < 2.0f * cap) return 1.0f / (2.0f * BOB_PI * cap);
    }
    return 0.0f;
}

BOB_DEV F3 sky_tr(const World& w, float z, float k) {
    float elevation = fmaxf(z, 0.0f) * 800.0f;
    float airMass = 1601.0f / (sqrtf(elevation * elevation + 1601.0f) + elevation);
    F3 scatter = F3(0.046f, 0.108f, 0.265f) + 0.023f * w.horizon.w;
    return vexp(-airMass * (scatter * k + F3(0.03f, 0.035f, 0.002f)));
}

BOB_DEV F3 sky(const World& w, F3 d) {
    float z = d.z;
    F3 glow = xyz(w.glow) * expf(-fmaxf(0.0f, z) / fmaxf(1e-3f, w.glow.w));
    if (w.horizon.w > 0.0f) {
        F3 s = xyz(w.sun);
        float cg = dot(d, s);
        float mie = 0.021f * w.horizon.w;
        float hg = 1.5776f - 1.52f * cg;
        float pm = mie * 0.0337f / (hg * sqrtf(hg));
        F3 rayleigh = F3(0.046f, 0.108f, 0.265f);
        F3 scatter = rayleigh * (0.0597f * (1.0f + cg * cg)) + pm;
        F3 extinction = rayleigh + mie * 1.1f;
        F3 tv = sky_tr(w, z, 1.0f);
        float k = 1.0f - saturate(z);
        F3 ts = sky_tr(w, s.z, k * k * k * k) + 0.2f * sky_tr(w, s.z, 0.15f);
        F3 c = (scatter / extinction) * (F3(1.0f) - tv) * ts *
               (4.0f * w.sun.w * w.top.w * smoothstepf(-0.12f, 0.0f, s.z));
        return mix(c, xyz(w.bottom) * lum(c), sqrtf(fmaxf(-z, 0.0f))) + glow;
    }
    F3 c = z >= 0.0f ? mix(xyz(w.horizon), xyz(w.top), powf(z, 0.6f))
                     : mix(xyz(w.horizon), xyz(w.bottom), powf(-z, 0.4f));
    return c * w.top.w + glow;
}

// Lat-long coordinates in texel units, horizontal seam wrapped. Using atan2
// for elevation preserves angular precision when d.z rounds to +/-1.
BOB_DEV F2 env_pixel(const World& w, F3 d) {
    float r = sqrtf(d.x * d.x + d.y * d.y);
    float phi = r > 0.0f ? atan2f(d.y, d.x) : 0.0f;
    float u = 0.5f - (phi - w.hdri.x) / (2.0f * BOB_PI);
    float v = atan2f(r, d.z) / BOB_PI;
    return F2(fractf(u), saturate(v)) * F2(float(w.image.x), float(w.image.y));
}

BOB_DEV F3 environment(const World& w, F3 d, const float4* pixels) {
    if (w.image.x == 0u) return sky(w, d);
    F2 pos = env_pixel(w, d) - F2(0.5f, 0.5f);
    pos.y = clampf(pos.y, 0.0f, float(w.image.y - 1u));
    F2 t = fract2(pos);
    u32 x0 = pos.x < 0.0f ? w.image.x - 1u : u32(pos.x);
    u32 x1 = x0 + 1u == w.image.x ? 0u : x0 + 1u;
    u32 row0 = w.image.z + u32(pos.y) * w.image.x;
    u32 row1 = w.image.z + min(u32(pos.y) + 1u, w.image.y - 1u) * w.image.x;
    F3 a = mix(xyz(pixels[row0 + x0]), xyz(pixels[row0 + x1]), t.x);
    F3 b = mix(xyz(pixels[row1 + x0]), xyz(pixels[row1 + x1]), t.x);
    return mix(a, b, t.y) * w.top.w;
}

BOB_DEV float env_pdf(const World& w, F3 d, const float4* pixels) {
    u32 count = w.image.x * w.image.y;
    if (count == 0u) return 0.0f;
    F2 ep = env_pixel(w, d);
    u32 ix = min(u32(ep.x), w.image.x - 1u), iy = min(u32(ep.y), w.image.y - 1u);
    u32 i = iy * w.image.x + ix;
    const float4* image = pixels + w.image.z;
    float weight = image[i].w - (i == 0u ? 0.0f : image[i - 1u].w);
    float total = image[count - 1u].w;
    float sinTheta = fmaxf(sqrtf(d.x * d.x + d.y * d.y), 1e-6f);
    return total > 0.0f ? (weight / total) * float(count) / (2.0f * BOB_PI * BOB_PI * sinTheta) : 0.0f;
}

// pixels.w is the prefix sum of luminance times the row's solid-angle factor.
BOB_DEV F3 sample_env(const World& w, Rng& rng, const float4* pixels) {
    u32 count = w.image.x * w.image.y;
    if (count == 0u) return F3(0.0f, 0.0f, 1.0f);
    const float4* image = pixels + w.image.z;
    float u = rng.f() * image[count - 1u].w;
    u32 lo = 0u, hi = count - 1u;
    while (lo < hi) {
        u32 mid = lo + ((hi - lo) >> 1u);
        if (image[mid].w < u) lo = mid + 1u;
        else hi = mid;
    }
    float x = float(lo % w.image.x) + rng.f();
    float y = float(lo / w.image.x) + rng.f();
    float theta = BOB_PI * y / float(w.image.y);
    float phi = (0.5f - x / float(w.image.x)) * (2.0f * BOB_PI) + w.hdri.x;
    return F3(sinf(theta) * cosf(phi), sinf(theta) * sinf(phi), cosf(theta));
}

BOB_DEV void fog(const World& w, F3 o, F3 d, float tmax,
                 F3& radiance, F3& beta) {
    if (w.bottom.w <= 0.0f) return;
    float depth = w.bottom.w * tmax;
    if (w.fog.w > 0.0f) {
        // Integrate from the lower endpoint. This keeps exp(-a) bounded
        // even for downward rays that never encounter geometry.
        float h = w.fog.w;
        float lowerZ = o.z + fminf(d.z, 0.0f) * tmax;
        float a = fabsf(d.z) * tmax / h;
        float integral = a < 1e-3f ? tmax * (1.0f - 0.5f * a + a * a / 6.0f)
                                   : (1.0f - expf(-a)) * h / fabsf(d.z);
        depth = w.bottom.w * integral * expf(clampf(-lowerZ / h, -80.0f, 80.0f));
    }
    float tr = expf(-fminf(80.0f, depth));
    F3 color = w.horizon.w > 0.0f ? sky(w, unit(F3(d.x, d.y, fmaxf(d.z, 0.03f))))
                                  : xyz(w.fog) * w.top.w;
    radiance += beta * color * (1.0f - tr);
    beta *= tr < 1e-4f ? 0.0f : tr;
}
