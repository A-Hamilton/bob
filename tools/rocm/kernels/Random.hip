// The same Owen-scrambled Sobol pairs as Bob (math.rs). The fallback PCG
// stream persists across batches, so changing their size doesn't change noise.
#pragma once
#include "Shared.hip"

BOB_DEV u32 hash32(u32 x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

BOB_DEV u32 scramble(u32 v, u32 seed) {
    v += seed;
    v ^= v * 0x6c50b47cu;
    v ^= v * 0xb82f1e52u;
    v ^= v * 0xc7afe638u;
    return v ^ (v * 0x8d22f6e6u);
}

BOB_DEV u32 revbits(u32 x) {
    x = ((x & 0xffff0000u) >> 16) | ((x & 0x0000ffffu) << 16);
    x = ((x & 0xff00ff00u) >> 8) | ((x & 0x00ff00ffu) << 8);
    x = ((x & 0xf0f0f0f0u) >> 4) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x & 0xccccccccu) >> 2) | ((x & 0x33333333u) << 2);
    x = ((x & 0xaaaaaaaau) >> 1) | ((x & 0x55555555u) << 1);
    return x;
}

struct Rng {
    u64 state, inc;
    u32 key, idx, dim, next;

    BOB_DEV void init(u32 rawx, u32 rawy, u32 pixel, u32 first, u32 savedx, u32 savedy) {
        u64 seed = (((u64(rawy) << 32) | u64(rawx)) * 0x9E3779B97F4A7C15ull) ^ u64(pixel);
        inc = 2ull * u64(pixel + 1u) + 1ull;
        key = u32(seed ^ (seed >> 32));
        state = (first == 0u) ? (inc + seed) * 6364136223846793005ull + inc
                              : ((u64(savedy) << 32) | u64(savedx));
        next = 0u;
    }
    BOB_DEV void start(u32 sampleIndex) { idx = sampleIndex; dim = 0u; }
    BOB_DEV float f() {
        u32 u;
        if (dim < 24u) {
            u32 d = dim++;
            if (d & 1u) {
                u = next;
            } else {
                u32 ps = hash32(key ^ hash32(d));
                u32 z = revbits(scramble(revbits(idx), ps));
                u32 y = z;
                y ^= (y >> 1) & 0x55555555u;
                y ^= (y >> 2) & 0x33333333u;
                y ^= (y >> 4) & 0x0f0f0f0fu;
                y ^= (y >> 8) & 0x00ff00ffu;
                y ^= y >> 16;
                next = revbits(scramble(y, hash32(ps ^ 0x5bd1e995u)));
                u = revbits(scramble(z, hash32(ps)));
            }
        } else {
            u64 old = state;
            state = old * 6364136223846793005ull + inc;
            u32 x = u32(((old >> 18) ^ old) >> 27);
            u32 r = u32(old >> 59);
            u = (x >> r) | (x << ((32u - r) & 31u));
        }
        return fminf(float(u) * 0x1p-32f, 0x1.fffffep-1f);
    }
    BOB_DEV F2 pair() {
        float x = f();
        return F2(x, f());
    }
};
