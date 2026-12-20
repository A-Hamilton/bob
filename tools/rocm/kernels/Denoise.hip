// Port of Bob's variance-guided à trous filter. The two scratch buffers hold
// irradiance (RGB) and its local standard error (A) between passes.
#pragma once
#include "Shared.hip"

extern "C" __global__ void denoise_prepare(const Config* cfg,
                                           const Output* pixels,
                                           float4* dst) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    u32 w = cfg->frame.x, h = cfg->frame.y;
    if (x >= w || y >= h) return;
    const u32 i = y * w + x;
    const float inv = 1.0f / float(cfg->frame.z);
    const F3 a = xyz(pixels[i].albedo) * inv;
    F3 c = xyz(pixels[i].color) * inv;
    // A single sample has zero estimated variance. Reconstructing it by
    // subtraction can instead leave a small positive rounding residual.
    if (cfg->frame.z == 1u) {
        dst[i] = f4(c / vmax(a, 0.01f), 0.0f);
        return;
    }
    float neighborMax = 0.0f, varianceSum = 0.0f;
    float centerLum = 0.0f, centerVariance = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = int(x) + dx, qy = int(y) + dy;
            if (qx < 0 || qy < 0 || qx >= int(w) || qy >= int(h)) continue;
            float4 moment = pixels[u32(qy) * w + u32(qx)].color;
            float l = lum(F3(moment.x, moment.y, moment.z) * inv);
            float variance = fmaxf(0.0f, moment.w * inv - l * l) * inv;
            varianceSum += variance;
            if (dx == 0 && dy == 0) {
                centerLum = l;
                centerVariance = variance;
            } else {
                neighborMax = fmaxf(neighborMax, l);
            }
        }
    }

    // Reject isolated, high-variance fireflies while retaining stable glints.
    float limit = 2.0f * neighborMax + 0.02f;
    if (centerLum > limit && 2.0f * sqrtf(centerVariance) > centerLum)
        c *= limit / centerLum;

    // As on the CPU, divide by nine even where the window crosses an edge.
    float sd = sqrtf(varianceSum / 9.0f) / fmaxf(lum(a), 0.01f);
    dst[i] = f4(c / vmax(a, 0.01f), sd);
}

extern "C" __global__ void denoise_atrous(const Config* cfg,
                                          const Output* pixels,
                                          const float4* src,
                                          float4* dst,
                                          u32 spacing) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    u32 w = cfg->frame.x, h = cfg->frame.y;
    if (x >= w || y >= h) return;
    const u32 i = y * w + x;
    const float inv = 1.0f / float(cfg->frame.z);
    const float4 p = src[i];
    const F3 pn = xyz(pixels[i].normal) * inv;
    const F3 pa = xyz(pixels[i].albedo) * inv;
    const float pl = lum(xyz(p));
    const float invSigma = 1.0f / (4.0f * p.w + 0.02f * pl + 1e-4f);
    const float taps[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    F3 sum(0.0f);
    float weightSum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int qy = int(y) + dy * int(spacing);
        if (qy < 0 || qy >= int(h)) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            int qx = int(x) + dx * int(spacing);
            if (qx < 0 || qx >= int(w)) continue;
            u32 j = u32(qy) * w + u32(qx);
            F3 q = xyz(src[j]);
            // Do not renormalize mean normals. Their length encodes agreement
            // between samples and suppresses mixing across silhouettes.
            float wn = fmaxf(dot(pn, xyz(pixels[j].normal) * inv), 0.0f);
            wn *= wn;
            wn *= wn;
            wn *= wn;
            wn *= wn;
            wn *= wn;
            F3 da = pa - xyz(pixels[j].albedo) * inv;
            float dl = fabsf(pl - lum(q)) * invSigma;
            float weight = taps[dx + 2] * taps[dy + 2] * wn
                         * expf(-50.0f * dot(da, da) - dl);
            sum += q * weight;
            weightSum += weight;
        }
    }

    F3 filtered = weightSum > 1e-12f ? sum / weightSum : xyz(p);
    // The fourth pass restores albedo directly into the linear RGB output.
    dst[i] = spacing == 8u ? f4(filtered * vmax(pa, 0.01f), 1.0f)
                           : f4(filtered, p.w * 0.7f);
}
