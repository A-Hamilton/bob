#pragma once

struct CurveStats {
    char device[128], error[2048];
    float init_ms, compute_ms, copy_ms;
    unsigned ordinal, nverts, ntris;
};

#ifdef _WIN32
#define BOB_CURVE_API extern "C" __declspec(dllexport)
#else
#define BOB_CURVE_API extern "C" __attribute__((visibility("default")))
#endif

// Both APIs return indexed position and triangle triples in the input units.
// The caller supplies aligned buffers and a trusted PTX program (excluding NUL).
// Allocate 64 * segments positions and 96 * segments triangles for the tee.
// Gear capacities are 8 * N and 16 * N respectively, where
// N = root_segments + teeth * (4 * bevel_segments + 12) + 3 * bore_segments.
BOB_CURVE_API int bob_cuda_tee_v1(const char *ptx, unsigned ptSize, const double *params,
                                 unsigned ordinal, double *vertices, unsigned *faces,
                                 CurveStats *stats);
BOB_CURVE_API int bob_cuda_gear_v1(const char *ptx, unsigned ptSize, const double *params,
                                  unsigned ordinal, double *vertices, unsigned *faces,
                                  CurveStats *stats);
