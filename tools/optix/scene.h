#pragma once
#include <cuda.h>
#include <vector_types.h>
#include <optix.h>

// Device launch parameters shared by host.cpp and pathtrace.cu. Positions and
// normals are in Bob's Z-up world space. Buffers are dense, in triangle order.
struct Params {
    OptixTraversableHandle gas;
    const float3 *vertices;               // 3 * ntris positions, with no index buffer
    const float3 *normals;                // 3 * ntris corner normals, then 3 * ntris
                                          // adjacent face normals opposite each corner
    const unsigned *materialIds;          // ntris zero-based material indices
    const float4 *materials;              // 4 rows per material (see below)
    const float4 *lights;                 // 4 rows per light, null if nlights == 0
    const float4 *scene;                  // 12 rows for camera, world and display
    float4 *image;                        // width * height RGBA pixels, top row first
    unsigned width, height, start, count; // sample interval [start, start+count)
    unsigned total, bounces, nlights, seed;
    unsigned ntris, padding;
};

// Layout produced by setup_scene.py. Each row is one float4 in XYZW order.
// Material:
//   0  base RGB, metallic
//   1  roughness, transmission, index of refraction, rounded-edge radius
//   2  emitted RGB, opacity
//   3  clearcoat, coat roughness, sheen, reserved
// Light:
//   0  position XYZ, kind (0 point, 1 area, 2 spot, 3 sun)
//   1  direction XYZ, area side length or sun visible to camera (1 for world sun)
//   2  color RGB, power
//   3  radius, cos(outer spot angle), cos(inner spot angle), cos(sun half-angle)
// Scene:
//   0  camera origin XYZ, tan(vertical field of view / 2)
//   1  forward XYZ, aperture diameter
//   2  right XYZ, focus distance
//   3  up XYZ, orthographic half-height (0 for perspective)
//   4  sky zenith RGB, environment strength
//   5  horizon RGB, ground enabled
//   6  sky nadir RGB, ground height
//   7  ground RGB, ground roughness
//   8  ray epsilon, indirect clamp, ground metallic, reserved
//   9  transparent shadows enabled, reserved, reserved, reserved
//  10  exposure multiplier, curve (0 ACES, 1 AgX, 2 filmic, 3 linear),
//      reserved, display transform enabled (1 for sRGB 0..255, 0 for linear HDR)
//  11  reserved
// A zero sample count in a launch selects the final display-only pass.

#ifndef __CUDACC__
struct Stats {
    char device[128];
    char error[2048];
    float init_ms, build_ms, trace_ms, denoise_ms, copy_ms;
    int major, minor, ordinal;
};

#ifdef _WIN32
#define BOB_OPTIX_API extern "C" __declspec(dllexport)
#else
#define BOB_OPTIX_API extern "C" __attribute__((visibility("default")))
#endif

// One synchronous render. All pointers here are caller-owned, aligned host
// buffers with the lengths specified above, valid until return. The caller
// supplies trusted PTX matching this ABI. ptSize excludes the terminating NUL.
// ordinal is a zero-based CUDA device index after CUDA_VISIBLE_DEVICES filtering.
// Returns 0 on success, 1 on failure with a diagnostic in stats->error.
BOB_OPTIX_API int bob_optix_render_v1(const char *ptx, unsigned ptSize, const float3 *vertices,
                                      const float3 *normals, const unsigned *ids, unsigned ntris,
                                      const float4 *materials, unsigned nmats, const float4 *lights,
                                      unsigned nlights, const float4 *scene, unsigned width,
                                      unsigned height, unsigned samples, unsigned bounces,
                                      unsigned seed, unsigned denoise, unsigned ordinal,
                                      float4 *image, Stats *stats);

// To reuse a renderer, initialize a void *handle to nullptr and pass &handle
// to every frame and to close. At most one session can be open in the library.
// Keep the same thread, ordinal and PTX bytes until close. Other frame inputs
// may change freely. A null session argument selects the one-shot API above.
// The private CUDA context is detached between calls. init_ms is zero on reuse.
// Input errors preserve the handle. GPU errors invalidate it and set it to null.
BOB_OPTIX_API int
bob_optix_render_frame_v1(void **session, const char *ptx, unsigned ptSize, const float3 *vertices,
                          const float3 *normals, const unsigned *ids, unsigned ntris,
                          const float4 *materials, unsigned nmats, const float4 *lights,
                          unsigned nlights, const float4 *scene, unsigned width, unsigned height,
                          unsigned samples, unsigned bounces, unsigned seed, unsigned denoise,
                          unsigned ordinal, float4 *image, Stats *stats);

// Release the session before unloading this library, including on error paths.
// Returns 0 on success (including an already null handle), 1 on failure.
BOB_OPTIX_API int bob_optix_close_v1(void **session);
#endif
