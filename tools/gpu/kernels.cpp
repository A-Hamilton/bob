// Every kernel of the GPU build, compiled for NVIDIA cards, for AMD cards and for the CPU
// (standin.cpp). The kernels are the shaders of the Metal build, taken as they are: include/ has the
// two headers they ask for.
#if defined(__CUDA__) || defined(__HIP__)
#pragma clang force_cuda_host_device begin
// The path loop belongs in its kernel: across a call its whole state would have to be in memory.
#define noinline always_inline
#endif

#define BOB_ENTER_FIRST  // include/metal_raytracing has it, Metal has not

namespace {  // so that nothing is kept but the entries below

#include "../metal/shaders/Shared.metal"
struct Sheet;
CALLED float4 mat_fbm(float3 q, uint octaves);
CALLED Mat eval_material(const device RawMat &m, float3 pw, thread float3 &n, float3 d, float fp,
                         const device ImageInfo *info, const device float4 *pixels, thread const Sheet &sheet);
#include "../metal/shaders/Random.metal"
#include "../metal/shaders/BSDF.metal"
#include "../metal/shaders/Materials.metal"
#include "../metal/shaders/Lights.metal"
#include "../metal/shaders/Intersect.metal"
#include "../metal/shaders/Trace.metal"
#include "../metal/shaders/Denoise.metal"
#include "../metal/shaders/Finish.metal"
#include "queue.h"

// Motion blur: adds a moment to those before, and after the last makes the samples of the whole frame.
// The noise is that within the moments, as on the CPU: what moves is not noise. In between, `squares`
// is the sum of the variances of the moments.
FN void add_moment(Output *all, Output *pixels, uint moment, bool last, uint i) {
    Output p = pixels[i], a = {};
    if (moment) a = all[i];
    a.squares.xyz += pixel_variances(p);
    a.color.xyz += p.color.xyz, a.albedo.xyz += p.albedo.xyz, a.normal.xyz += p.normal.xyz, a.normal.w += p.normal.w;
    if (!last) {
        all[i] = a;
        return;
    }
    float hits = max(a.normal.w, 1.0f), inv = a.albedo.w = 1.0f / hits, each = 1.0f / float(moment + 1u);
    float3 c = a.color.xyz * inv, b = a.albedo.xyz * inv, n = a.normal.xyz * inv;
    a.squares.xyz = (a.squares.xyz * (each * each) * hits + float3(dot(c, c), dot(b, b), dot(n, n))) * hits;
    pixels[i] = a;
}
}
#undef noinline

// What a launch hands over, the same for every kernel. bridge.rs has it too. The camera and the world
// go along by value, because reading an argument costs next to nothing on a card.
struct Job {
    Config cfg;
    const float4 *vertices;
    const Attr *attrs;
    const float4 *edges;
    const RawMat *materials;
    const Light *lights;
    const Emitter *emitters;
    const ImageInfo *info;
    const float4 *pixels;
    primitive_acceleration_structure geometry;
    Output *outputs;
    float4 *a, *b, *c, *d;  // images, in the order of the kernel's own arguments
    void *out;              // hit counts while tracing, then the picture
    float4 settings;
    uint4 batch;            // first sample, samples, left, top
    uint2 size;             // of this launch in pixels
    uint2 knobs;
};
static_assert(sizeof(Job) == 448 && sizeof(Config) == 272 && sizeof(RawMat) == 224 && sizeof(Light) == 112
              && sizeof(Output) == 64 && sizeof(TreeNode) == 64);

// Work goes out in groups of 8 by 8 pixels.
#if defined(__NVPTX__)
#define LANE __nvvm_read_ptx_sreg_tid_x()
#define GROUP uint2(__nvvm_read_ptx_sreg_ctaid_x(), __nvvm_read_ptx_sreg_ctaid_y())
#define ENTRY extern "C" __attribute__((global)) void
#elif defined(__AMDGCN__)
#define LANE __builtin_amdgcn_workitem_id_x()
#define GROUP uint2(__builtin_amdgcn_workgroup_id_x(), __builtin_amdgcn_workgroup_id_y())
#define ENTRY extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(64, 64))) void
#elif defined(__CUDA__) || defined(__HIP__)
#define LANE 0u
#define GROUP uint2(0u)
#define ENTRY extern "C" __attribute__((global)) void
#else
static thread_local uint LANE;
static thread_local uint2 GROUP;
#define ENTRY static void
#endif

#define EACH_PIXEL(call)                                                      \
    {                                                                         \
        uint lane = LANE;                                                     \
        uint2 p = GROUP * 8u + uint2(lane & 7u, lane >> 3);                   \
        if (p.x < j.size.x && p.y < j.size.y) call;                           \
    }
ENTRY bob_trace(Job j) EACH_PIXEL(trace_pixels(j.cfg, j.vertices, j.attrs, j.edges, j.materials, j.lights, j.emitters,
                                               j.info, j.pixels, j.geometry, j.outputs, j.batch, (uint *)j.out, p))

// The kernels of the queue. A launch is a grid of groups 1024 wide.
#define EACH_ITEM(call)                                                                                            \
    {                                                                                                              \
        uint lane = LANE, i = (GROUP.y * 1024u + GROUP.x) * 64u + lane;                                            \
        Queue q = {(uint *)j.out, j.batch.y, j.a, j.b, (Branch *)j.c, j.knobs.x};                                  \
        Scene sc = {&j.cfg, j.vertices, j.attrs, j.edges, j.materials, j.lights, j.emitters, j.info, j.pixels, j.geometry}; \
        call;                                                                                                      \
    }
#ifdef BOB_NO_QUEUE  // to measure what the queue gives, with BOB_GPU_LOOP=1
#undef EACH_ITEM
#define EACH_ITEM(call) {}
#endif
ENTRY bob_extend(Job j) EACH_ITEM(extend(j, q, sc, i, lane))
ENTRY bob_shade(Job j) EACH_ITEM(shade(j, q, sc, i, lane, false))
ENTRY bob_shade_clear(Job j) EACH_ITEM(shade(j, q, sc, i, lane, true))
ENTRY bob_shadow(Job j) EACH_ITEM(shadow(q, sc, i))

ENTRY bob_moment(Job j) EACH_PIXEL(add_moment((Output *)j.a, j.outputs, j.knobs.x, j.knobs.y, p.y * j.size.x + p.x))
ENTRY bob_prepare(Job j) EACH_PIXEL(denoise_prepare(j.cfg, j.outputs, j.a, j.b, j.c, p))
ENTRY bob_paint(Job j) EACH_PIXEL(denoise_paint(j.cfg, j.outputs, j.a, j.b, j.knobs.x, p))
ENTRY bob_filter(Job j) EACH_PIXEL(denoise_atrous(j.cfg, j.outputs, j.a, j.b, j.c, j.knobs.x, j.knobs.y, p))
ENTRY bob_resolve(Job j) EACH_PIXEL(resolve_color(j.cfg, j.settings, j.outputs, j.a, p))
ENTRY bob_bloom_start(Job j) EACH_PIXEL(bloom_start(j.cfg, j.settings, j.a, j.b, p))
ENTRY bob_bloom_pass(Job j) EACH_PIXEL(bloom_pass(j.cfg, j.settings, j.a, j.b, j.c, j.knobs.x, p))
ENTRY bob_finish(Job j) EACH_PIXEL(finish_image(j.cfg, j.settings, j.a, (uchar4 *)j.out, p))

#if defined(__CUDA__) || defined(__HIP__)
#pragma clang force_cuda_host_device end
#endif
