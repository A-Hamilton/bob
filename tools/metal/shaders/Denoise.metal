// Port of Bob's variance-guided à trous filter. The two scratch buffers hold
// irradiance (RGB) and its local standard error (A) between passes.
kernel void denoise_prepare(constant Config &cfg [[buffer(0)]],
                            device const Output *pixels [[buffer(1)]],
                            device float4 *dst [[buffer(2)]],
                            uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    const float inv = pixels[i].albedo.w;
    const float3 a = pixels[i].albedo.xyz * inv;
    float3 c = pixels[i].color.xyz * inv;
    // A single sample has zero estimated variance. Reconstructing it by
    // subtraction can instead leave a small positive rounding residual.
    if (cfg.frame.z == 1u) {
        dst[i] = float4(c / max(a, 0.01f), 0.0f);
        return;
    }
    float neighborMax = 0.0f, varianceSum = 0.0f;
    float centerLum = 0.0f, centerVariance = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 q = uint2(int2(xy) + int2(dx, dy));
            if (any(q >= size)) continue;
            uint j = q.y * size.x + q.x;
            float invHits = pixels[j].albedo.w;
            float4 moment = pixels[j].color * invHits;
            float l = lum(moment.xyz);
            float variance = pixels[j].normal.w > 1.0f ? max(0.0f, moment.w - l * l) * invHits : 0.0f;
            varianceSum += variance;
            if (dx == 0 && dy == 0) {
                centerLum = l;
                centerVariance = variance;
            } else {
                neighborMax = max(neighborMax, l);
            }
        }
    }

    // Reject isolated, high-variance fireflies while retaining stable glints.
    float limit = 2.0f * neighborMax + 0.02f;
    if (centerLum > limit && 2.0f * sqrt(centerVariance) > centerLum)
        c *= limit / centerLum;

    // As on the CPU, divide by nine even where the window crosses an edge.
    float sd = sqrt(varianceSum / 9.0f) / max(lum(a), 0.01f);
    dst[i] = float4(c / max(a, 0.01f), sd);
}

kernel void denoise_atrous(constant Config &cfg [[buffer(0)]],
                           device const Output *pixels [[buffer(1)]],
                           device const float4 *src [[buffer(2)]],
                           device float4 *dst [[buffer(3)]],
                           constant uint &spacing [[buffer(4)]],
                           uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    const float inv = pixels[i].albedo.w;
    const float4 p = src[i];
    const float3 pn = pixels[i].normal.xyz * inv;
    const float3 pa = pixels[i].albedo.xyz * inv;
    const float pl = lum(p.xyz);
    const float invSigma = 1.0f / (4.0f * p.w + 0.02f * pl + 1e-4f);
    const float taps[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float3 sum = 0.0f;
    float weightSum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        uint y = uint(int(xy.y) + dy * int(spacing));
        if (y >= size.y) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            uint x = uint(int(xy.x) + dx * int(spacing));
            if (x >= size.x) continue;
            uint j = y * size.x + x;
            float3 q = src[j].xyz;
            // Do not renormalize mean normals. Their length encodes agreement
            // between samples and suppresses mixing across silhouettes.
            float invHits = pixels[j].albedo.w;
            float wn = max(dot(pn, pixels[j].normal.xyz * invHits), 0.0f);
            wn *= wn;
            wn *= wn;
            wn *= wn;
            wn *= wn;
            wn *= wn;
            float3 da = pa - pixels[j].albedo.xyz * invHits;
            float dl = abs(pl - lum(q)) * invSigma;
            float weight = taps[dx + 2] * taps[dy + 2] * wn
                         * exp(-50.0f * dot(da, da) - dl);
            sum += weight * q;
            weightSum += weight;
        }
    }

    float3 filtered = weightSum > 1e-12f ? sum / weightSum : p.xyz;
    // Restore albedo on the last pass. Coverage must never be filtered.
    dst[i] = spacing == 8u ? float4(filtered * max(pa, 0.01f), pixels[i].normal.w)
                           : float4(filtered, p.w * 0.7f);
}
