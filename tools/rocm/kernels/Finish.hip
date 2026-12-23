// Final image stages from Bob's render.rt. settings is (exp2(EV), tone, bloom, lens).
// The denoiser already resolves its input, so this pass runs only without denoising.
#pragma once
#include "Shared.hip"
#include "Materials.hip"

extern "C" __global__ void resolve_color(const Config* cfg,
                                         float4 settings,
                                         const Output* pixels,
                                         float4* color) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cfg->frame.x || y >= cfg->frame.y) return;
    u32 i = y * cfg->frame.x + x;
    color[i] = f4(xyz(pixels[i].color) / float(cfg->frame.z), 1.0f);
}

// Subtract the light that will be redistributed by the three blur levels.
extern "C" __global__ void bloom_start(const Config* cfg,
                                       float4 settings,
                                       float4* color,
                                       float4* bright) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cfg->frame.x || y >= cfg->frame.y) return;
    u32 i = y * cfg->frame.x + x;
    F3 c = xyz(color[i]);
    float peak = max3(c);
    F3 b = c * (fmaxf(peak - 1.0f / settings.x, 0.0f) / fmaxf(peak, 1e-9f));
    bright[i] = f4(b, 0.0f);
    F3 rest = c - saturate(settings.z) * b;
    color[i] = make_float4(rest.x, rest.y, rest.z, 1.0f);
}

// Two pairs of separable box passes per level. Each level continues blurring
// the previous one; near a frame edge the remaining taps are renormalized.
extern "C" __global__ void bloom_pass(const Config* cfg,
                                      float4 settings,
                                      const float4* source,
                                      float4* dest,
                                      float4* color,
                                      u32 pass) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    u32 w = cfg->frame.x, h = cfg->frame.y;
    if (x >= w || y >= h) return;
    u32 level = pass / 4u;
    u32 radius = max(h / 360u, 1u) << (level * 2u);
    bool vertical = (pass & 1u) != 0;
    u32 pos = vertical ? y : x;
    u32 length = vertical ? h : w;
    u32 stride = vertical ? w : 1u;
    u32 i = y * w + x;
    u32 start = min(pos, radius);
    u32 count = start + 1u + min(length - 1u - pos, radius);
    u32 j = i - start * stride;
    F3 sum(0.0f);
    for (u32 k = 0; k < count; ++k, j += stride) sum += xyz(source[j]);
    F3 blurred = sum / float(count);
    dest[i] = f4(blurred, 0.0f);
    if ((pass & 3u) == 3u) {
        float weight = level == 0 ? 0.55f : (level == 1 ? 0.30f : 0.15f);
        F3 c = xyz(color[i]) + blurred * (weight * saturate(settings.z));
        color[i] = make_float4(c.x, c.y, c.z, color[i].w);
    }
}

BOB_DEV float finish_grain(u32 px, u32 py, u32 sx, u32 sy) {
    u64 z = u64(sx) | (u64(sy) << 32);
    return mat_hash(i64(px), i64(py), i64(z));
}

BOB_DEV float finish_bilinear(const float4* color, u32 w, u32 h, F2 uv, int ch) {
    F2 lim(float(w) - 1.001f, float(h) - 1.001f);
    F2 xyv = clamp2(uv - F2(0.5f, 0.5f), F2(0.0f, 0.0f), lim);
    u32 lox = u32(xyv.x), loy = u32(xyv.y);
    u32 hix = min(lox + 1u, w - 1u), hiy = min(loy + 1u, h - 1u);
    float tx = xyv.x - float(lox), ty = xyv.y - float(loy);
    u32 top = loy * w, bottom = hiy * w;
    float a = mixf(ch4(color[top + lox], ch), ch4(color[top + hix], ch), tx);
    float b = mixf(ch4(color[bottom + lox], ch), ch4(color[bottom + hix], ch), tx);
    return mixf(a, b, ty);
}

BOB_DEV F3 finish_lens(const Config* cfg, const float4* color, u32 px, u32 py, float k) {
    F2 center(float(cfg->frame.x) * 0.5f, float(cfg->frame.y) * 0.5f);
    F2 delta(float(px) + 0.5f - center.x, float(py) + 0.5f - center.y);
    float t = 1.0f + (delta.x * delta.x + delta.y * delta.y) / (center.y * center.y) * cfg->pos.w * cfg->pos.w;
    float v = mixf(1.0f, 1.0f / (t * t), k);
    v *= 1.0f + k * 0.08f * (finish_grain(px, py, cfg->options.x, cfg->options.y) - 0.5f);
    float e = k * 0.002f;
    float r = finish_bilinear(color, cfg->frame.x, cfg->frame.y,
                              F2(center.x + delta.x * (1.0f + e), center.y + delta.y * (1.0f + e)), 0);
    float g = color[py * cfg->frame.x + px].y;
    float b = finish_bilinear(color, cfg->frame.x, cfg->frame.y,
                              F2(center.x + delta.x * (1.0f - e), center.y + delta.y * (1.0f - e)), 2);
    return F3(r, g, b) * v;
}

BOB_DEV F3 finish_agx(F3 c) {
    F3 x(dot(c, F3(0.8425f, 0.0784f, 0.0792f)),
         dot(c, F3(0.0423f, 0.8785f, 0.0792f)),
         dot(c, F3(0.0424f, 0.0784f, 0.8791f)));
    F3 v = saturate3((vlog(vmax(x, 1e-10f)) * 1.442695f + 12.47393f) / 16.5f);
    F3 v2 = v * v, v4 = v2 * v2;
    F3 q = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v
         + 0.4298f * v2 + 0.1191f * v - 0.00232f;
    F3 o(dot(q, F3(1.1969f, -0.0980f, -0.0990f)),
         dot(q, F3(-0.0529f, 1.1519f, -0.0990f)),
         dot(q, F3(-0.0530f, -0.0980f, 1.1511f)));
    return vpow(vmax(o, 0.0f), 2.2f);
}

BOB_DEV F3 finish_tone(F3 c, u32 tone) {
    if (tone == 1u) return finish_agx(c);
    if (tone == 2u) return saturate3(F3(1.0f) - vexp(-1.2f * c));
    if (tone >= 3u) return saturate3(c);
    // The ACES fit clips to white before x = 8. Cap the input to avoid overflow.
    F3 x = vmin(c * 0.8f, 8.0f);
    return saturate3(x * (2.51f * x + 0.03f) / (x * (2.43f * x + 0.59f) + 0.14f));
}

BOB_DEV unsigned char to_byte(float v) {
    return (unsigned char)(saturate(v) * 255.0f + 0.5f);
}

extern "C" __global__ void finish_image(const Config* cfg,
                                        float4 settings,
                                        const float4* color,
                                        uchar4* out) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cfg->frame.x || y >= cfg->frame.y) return;
    u32 i = y * cfg->frame.x + x;
    F3 c = settings.w > 0.0f ? finish_lens(cfg, color, x, y, settings.w) : xyz(color[i]);
    F3 t = finish_tone(c * settings.x, u32(settings.y));
    F3 srgb(
        t.x <= 0.0031308f ? 12.92f * t.x : 1.055f * powf(t.x, 1.0f / 2.4f) - 0.055f,
        t.y <= 0.0031308f ? 12.92f * t.y : 1.055f * powf(t.y, 1.0f / 2.4f) - 0.055f,
        t.z <= 0.0031308f ? 12.92f * t.z : 1.055f * powf(t.z, 1.0f / 2.4f) - 0.055f);
    out[i] = make_uchar4(to_byte(srgb.x), to_byte(srgb.y), to_byte(srgb.z), 255);
}
