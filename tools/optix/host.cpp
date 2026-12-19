// OptiX 9.1 host for the Bob GPU renderer. The caller owns all host storage.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "scene.h"
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
static_assert(sizeof(float3) == 12 && sizeof(float4) == 16);
static_assert(sizeof(Params) == 104 && offsetof(Params, ntris) == 96);
static_assert(sizeof(Stats) == 2208);
std::mutex driverMutex; // OptiX stubs use a library-wide function table.

float elapsed(Clock::time_point t) {
    return std::chrono::duration<float, std::milli>(Clock::now() - t).count();
}

void cudaCheck(CUresult code, const char *call) {
    if (code == CUDA_SUCCESS) return;
    const char *name = nullptr, *message = nullptr;
    cuGetErrorName(code, &name);
    cuGetErrorString(code, &message);
    throw std::runtime_error(std::string(call) + ": " + (name ? name : "CUDA error") + " " +
                             std::to_string(int(code)) + " " + (message ? message : ""));
}

void optixCheck(OptixResult result, const char *call, const char *log = "") {
    if (result == OPTIX_SUCCESS) return;
    const char *name = optixGetErrorName(result);
    const char *message = optixGetErrorString(result);
    throw std::runtime_error(std::string(call) + ": " + (name ? name : "OptiX error") + " " +
                             std::to_string(int(result)) + " " + (message ? message : "") + " " +
                             log);
}
#define CU(call) cudaCheck((call), #call)
#define OX(call) optixCheck((call), #call)

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct Renderer {
    const std::thread::id owner = std::this_thread::get_id();
    Stats deviceInfo{};
    std::string program;
    CUcontext cudaContext = nullptr;
    CUstream stream = nullptr;
    void *optixLibrary = nullptr;
    OptixDeviceContext context = nullptr;
    OptixPipeline pipeline = nullptr;
    OptixShaderBindingTable sbt{};
    OptixDenoiser denoiser = nullptr;
    std::vector<CUdeviceptr> frameBuffers;

    Renderer() = default;
    Renderer(const Renderer &) = delete;
    Renderer &operator=(const Renderer &) = delete;
    ~Renderer() { shutdown(); }

    bool shutdown() noexcept {
        // Context destruction also handles partial initialization and failed launches.
        // OptiX owns its modules, program groups, pipeline and denoiser. Our private
        // CUDA context owns all cuMemAlloc buffers and the stream. Destroying it
        // restores the caller's previous context without resetting the primary.
        bool ok = true;
        if (stream && cuStreamSynchronize(stream) != CUDA_SUCCESS) ok = false;
        if (context && optixDeviceContextDestroy(context) != OPTIX_SUCCESS) ok = false;
        if (cudaContext && cuCtxDestroy(cudaContext) != CUDA_SUCCESS) ok = false;
        if (optixLibrary && optixUninitWithHandle(optixLibrary) != OPTIX_SUCCESS) ok = false;
        stream = nullptr;
        context = nullptr;
        cudaContext = nullptr;
        optixLibrary = nullptr;
        return ok;
    }

    static CUdeviceptr allocate(size_t bytes, const void *src = nullptr) {
        if (!bytes) return 0;
        CUdeviceptr ptr = 0;
        CU(cuMemAlloc(&ptr, bytes));
        if (src) CU(cuMemcpyHtoD(ptr, src, bytes));
        return ptr;
    }

    CUdeviceptr frameBuffer(size_t bytes, const void *src = nullptr) {
        CUdeviceptr ptr = allocate(bytes, src);
        if (ptr) frameBuffers.push_back(ptr);
        return ptr;
    }

    void finishFrame() {
        // No retained scene or high-water allocation when frame sizes change.
        CU(cuStreamSynchronize(stream));
        for (auto ptr : frameBuffers)
            CU(cuMemFree(ptr));
        frameBuffers.clear();
        CUcontext popped{};
        CU(cuCtxPopCurrent(&popped));
    }

    template <class T> T *upload(const T *src, size_t count) {
        return reinterpret_cast<T *>(frameBuffer(sizeof(T) * count, src));
    }

    void initialize(Stats &stats, unsigned ordinal, const char *ptx, size_t size) {
        CU(cuInit(0));
        int count = 0;
        CU(cuDeviceGetCount(&count));
        if (count <= 0) throw std::runtime_error("No CUDA devices visible to this process");
        if (ordinal >= static_cast<unsigned>(count))
            throw std::invalid_argument("Invalid CUDA device ordinal " + std::to_string(ordinal) +
                                        ". Visible device indices range from 0 to " +
                                        std::to_string(count - 1));
        CUdevice gpu{};
        CU(cuDeviceGet(&gpu, static_cast<int>(ordinal)));
        stats.ordinal = static_cast<int>(ordinal);
        CU(cuDeviceGetName(stats.device, static_cast<int>(sizeof(stats.device)), gpu));
        stats.device[sizeof(stats.device) - 1] = '\0';
        CU(cuDeviceGetAttribute(&stats.major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gpu));
        CU(cuDeviceGetAttribute(&stats.minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gpu));

        CUcontext created{};
#if CUDA_VERSION >= 13000
        CU(cuCtxCreate(&created, nullptr, 0, gpu));
#else
        CU(cuCtxCreate(&created, 0, gpu));
#endif
        cudaContext = created;
        // A blocking stream observes the default-stream HtoD parameter copies.
        CU(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
        OX(optixInitWithHandle(&optixLibrary));
        OptixDeviceContextOptions options{};
        OptixDeviceContext deviceContext{};
        OX(optixDeviceContextCreate(cudaContext, &options, &deviceContext));
        context = deviceContext;

        OptixPipelineCompileOptions pipelineOptions{};
        pipelineOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipelineOptions.numPayloadValues = 4;
        pipelineOptions.numAttributeValues = 2;
        pipelineOptions.pipelineLaunchParamsVariableName = "params";
        pipelineOptions.pipelineLaunchParamsSizeInBytes = sizeof(Params);
        pipelineOptions.usesPrimitiveTypeFlags =
            static_cast<unsigned>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
        OptixModule module{};
        OptixModuleCompileOptions moduleOptions{};
        moduleOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        moduleOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        char log[8193]{};
        size_t len = sizeof(log) - 1;
        optixCheck(optixModuleCreate(context, &moduleOptions, &pipelineOptions, ptx, size, log,
                                     &len, &module),
                   "optixModuleCreate", log);

        OptixProgramGroup groups[3]{};
        OptixProgramGroupDesc desc[3]{};
        desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc[0].raygen.module = module;
        desc[0].raygen.entryFunctionName = "__raygen__render";
        desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[1].miss.module = module;
        desc[1].miss.entryFunctionName = "__miss__miss";
        desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[2].hitgroup.moduleCH = module;
        desc[2].hitgroup.entryFunctionNameCH = "__closesthit__hit";
        OptixProgramGroupOptions groupOptions{};
        log[0] = 0;
        len = sizeof(log) - 1;
        optixCheck(optixProgramGroupCreate(context, desc, 3, &groupOptions, log, &len, groups),
                   "optixProgramGroupCreate", log);

        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        link.maxTraversableGraphDepth = 1;
        log[0] = 0;
        len = sizeof(log) - 1;
        optixCheck(
            optixPipelineCreate(context, &pipelineOptions, &link, groups, 3, log, &len, &pipeline),
            "optixPipelineCreate", log);
        OptixStackSizes stack{};
        Record records[3]{};
        for (int i = 0; i < 3; i++) {
            OX(optixUtilAccumulateStackSizes(groups[i], &stack, pipeline));
            OX(optixSbtRecordPackHeader(groups[i], &records[i]));
        }
        unsigned traversal = 0, state = 0, continuation = 0;
        OX(optixUtilComputeStackSizes(&stack, 1, 0, 0, &traversal, &state, &continuation));
        OX(optixPipelineSetStackSize(pipeline, traversal, state, continuation, 1));
        sbt.raygenRecord = allocate(sizeof(records), records);
        sbt.missRecordBase = sbt.raygenRecord + sizeof(Record);
        sbt.hitgroupRecordBase = sbt.raygenRecord + 2 * sizeof(Record);
        sbt.missRecordStrideInBytes = sbt.hitgroupRecordStrideInBytes = sizeof(Record);
        sbt.missRecordCount = sbt.hitgroupRecordCount = 1;
        CU(cuStreamSynchronize(stream));
    }

    void build(Params &p) {
        unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        CUdeviceptr verts = reinterpret_cast<CUdeviceptr>(p.vertices);
        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        auto &tri = input.triangleArray;
        tri.vertexBuffers = &verts;
        tri.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        tri.vertexStrideInBytes = sizeof(float3);
        tri.numVertices = 3 * p.ntris;
        tri.indexFormat = OPTIX_INDICES_FORMAT_NONE;
        tri.flags = &flags;
        tri.numSbtRecords = 1;
        OptixAccelBuildOptions options{};
        options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        options.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};
        OX(optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes));
        auto gas = frameBuffer(sizes.outputSizeInBytes);
        auto scratch = allocate(sizes.tempSizeInBytes);
        OX(optixAccelBuild(context, stream, &options, &input, 1, scratch, sizes.tempSizeInBytes,
                           gas, sizes.outputSizeInBytes, &p.gas, nullptr, 0));
        CU(cuStreamSynchronize(stream));
        if (scratch) CU(cuMemFree(scratch));
    }

    void trace(Params &p, CUdeviceptr buffer) {
        const size_t pixels = size_t(p.width) * p.height;
        const unsigned batch = pixels > 16000000   ? 1
                               : pixels >= 8000000 ? 2
                               : pixels >= 4000000 ? 4
                                                   : 8;
        for (p.start = 0; p.start < p.total; p.start += p.count) {
            p.count = std::min(batch, p.total - p.start);
            CU(cuMemcpyHtoD(buffer, &p, sizeof(p)));
            OX(optixLaunch(pipeline, stream, buffer, sizeof(p), &sbt, p.width, p.height, 1));
            CU(cuStreamSynchronize(stream));
        }
    }

    CUdeviceptr filter(CUdeviceptr input, unsigned width, unsigned height) {
        // OptiX 9.1 uses AOV beauty mode for its HDR model. A full-frame invocation
        // computes its own HDR average, so no exposure normalization is needed.
        if (!denoiser) {
            OptixDenoiserOptions options{};
            options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
            OX(optixDenoiserCreate(context, OPTIX_DENOISER_MODEL_KIND_AOV, &options, &denoiser));
        }
        OptixDenoiserSizes sizes{};
        OX(optixDenoiserComputeMemoryResources(denoiser, width, height, &sizes));
        auto state = frameBuffer(sizes.stateSizeInBytes);
        auto scratch = frameBuffer(sizes.withoutOverlapScratchSizeInBytes);
        OX(optixDenoiserSetup(denoiser, stream, width, height, state, sizes.stateSizeInBytes,
                              scratch, sizes.withoutOverlapScratchSizeInBytes));
        OptixDenoiserLayer layer{};
        layer.type = OPTIX_DENOISER_AOV_TYPE_BEAUTY;
        layer.input = {input,
                       width,
                       height,
                       unsigned(width * sizeof(float4)),
                       unsigned(sizeof(float4)),
                       OPTIX_PIXEL_FORMAT_FLOAT4};
        layer.output = layer.input;
        layer.output.data = frameBuffer(size_t(width) * height * sizeof(float4));
        OptixDenoiserGuideLayer guide{};
        OptixDenoiserParams optionsHDR{};
        OX(optixDenoiserInvoke(denoiser, stream, &optionsHDR, state, sizes.stateSizeInBytes, &guide,
                               &layer, 1, 0, 0, scratch, sizes.withoutOverlapScratchSizeInBytes));
        CU(cuStreamSynchronize(stream));
        return layer.output.data;
    }
};

// Only a successfully detached renderer can outlive the call. Keep the
// process-wide OptiX dispatch table loaded exclusively until it is closed.
Renderer *active = nullptr; // guarded by driverMutex

bool ownsSession(void **session) {
    return active && session && *session == active && active->owner == std::this_thread::get_id();
}

std::unique_ptr<Renderer> resume(void **session) {
    // Transfer ownership before touching CUDA. Any driver or rendering error
    // now tears down the whole session, including partially built frames.
    std::unique_ptr<Renderer> renderer(active);
    *session = active = nullptr;
    CU(cuCtxPushCurrent(renderer->cudaContext));
    return renderer;
}

template <class T> bool aligned(const T *ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % alignof(T) == 0;
}

bool finiteRow(const float3 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool finiteRow(const float4 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

template <class T> void checkRows(const T *rows, size_t count, const char *field) {
    if (!count) return;
    if (!rows || !aligned(rows))
        throw std::invalid_argument(std::string("Missing or misaligned ") + field);
    for (size_t i = 0; i < count; ++i) {
        if (!finiteRow(rows[i]))
            throw std::invalid_argument(std::string("Nonfinite ") + field + " at row " +
                                        std::to_string(i));
    }
}

bool isMode(float x) {
    return x == 0 || x == 1 || x == 2 || x == 3;
}
} // namespace

BOB_OPTIX_API int bob_optix_render_v1(const char *ptx, unsigned ptSize, const float3 *vertices,
                                      const float3 *normals, const unsigned *ids, unsigned ntris,
                                      const float4 *materials, unsigned nmats, const float4 *lights,
                                      unsigned nlights, const float4 *scene, unsigned width,
                                      unsigned height, unsigned samples, unsigned bounces,
                                      unsigned seed, unsigned denoise, unsigned ordinal,
                                      float4 *image, Stats *stats) {
    return bob_optix_render_frame_v1(nullptr, ptx, ptSize, vertices, normals, ids, ntris, materials,
                                     nmats, lights, nlights, scene, width, height, samples, bounces,
                                     seed, denoise, ordinal, image, stats);
}

BOB_OPTIX_API int bob_optix_close_v1(void **session) {
    if (!session || !aligned(session)) return 1;
    try {
        std::lock_guard<std::mutex> lock(driverMutex);
        if (!*session) return 0;
        if (!ownsSession(session)) return 1;
        return resume(session)->shutdown() ? 0 : 1;
    } catch (...) {
        return 1;
    }
}

BOB_OPTIX_API int
bob_optix_render_frame_v1(void **session, const char *ptx, unsigned ptSize, const float3 *vertices,
                          const float3 *normals, const unsigned *ids, unsigned ntris,
                          const float4 *materials, unsigned nmats, const float4 *lights,
                          unsigned nlights, const float4 *scene, unsigned width, unsigned height,
                          unsigned samples, unsigned bounces, unsigned seed, unsigned denoise,
                          unsigned ordinal, float4 *image, Stats *stats) {
    if (!stats || !aligned(stats)) return 1;
    *stats = {};
    stats->ordinal = -1;
    try {
        if (session && !aligned(session))
            throw std::invalid_argument("Misaligned OptiX session handle");
        if (!ptx || !ptSize || !ids || !image || !aligned(ids) || !aligned(image))
            throw std::invalid_argument("Missing PTX or invalid material ID or output buffer");
        if (!width || !height || width > 16384 || height > 16384 ||
            size_t(width) * height > 67108864)
            throw std::invalid_argument(
                "Expected positive image dimensions up to 16384 and at most 64 Mi pixels");
        if (!samples || samples > 65536 || bounces > 64 || denoise > 1)
            throw std::invalid_argument(
                "Expected 1-65536 samples, 0-64 bounces and denoise 0 or 1");
        // GPU code uses 32-bit indices into both normal blocks and packed float4 rows.
        if (!ntris || !nmats || ntris > UINT_MAX / 6 || nmats > UINT_MAX / 4 ||
            nlights > UINT_MAX / 4)
            throw std::invalid_argument("Invalid triangle, material or light count");
        if (ordinal > static_cast<unsigned>(INT_MAX))
            throw std::invalid_argument("CUDA device ordinal exceeds the driver range");
        checkRows(scene, 12, "scene");
        if (scene[8].x <= 0 || !isMode(scene[10].y) || (scene[10].w != 0 && scene[10].w != 1))
            throw std::invalid_argument("Invalid ray epsilon, tone curve or display flag");
        checkRows(materials, size_t(nmats) * 4, "materials");
        checkRows(lights, size_t(nlights) * 4, "lights");
        for (unsigned i = 0; i < nlights; ++i) {
            if (!isMode(lights[4 * i].w) || (lights[4 * i].w == 1 && lights[4 * i + 1].w <= 0))
                throw std::invalid_argument("Invalid light kind or area light size");
        }
        for (unsigned i = 0; i < ntris; ++i) {
            if (ids[i] >= nmats)
                throw std::invalid_argument("Out-of-bounds triangle material index");
        }
        checkRows(vertices, size_t(ntris) * 3, "vertices");
        checkRows(normals, size_t(ntris) * 6, "normals");

        std::lock_guard<std::mutex> lock(driverMutex);
        std::unique_ptr<Renderer> renderer;
        if (active) {
            if (!ownsSession(session))
                throw std::invalid_argument(
                    "An OptiX session is already open. Use its handle and owning thread");
            if (active->deviceInfo.ordinal != static_cast<int>(ordinal) ||
                active->program.compare(0, std::string::npos, ptx, ptSize) != 0)
                throw std::invalid_argument(
                    "Close the OptiX session before changing device or PTX");
            *stats = active->deviceInfo;
            renderer = resume(session);
        } else {
            if (session && *session) throw std::invalid_argument("Invalid OptiX session handle");
            auto start = Clock::now();
            renderer = std::make_unique<Renderer>();
            renderer->initialize(*stats, ordinal, ptx, ptSize);
            if (session) {
                renderer->deviceInfo = *stats;
                renderer->program.assign(ptx, ptSize);
            }
            stats->init_ms = elapsed(start);
        }

        Renderer &r = *renderer;
        auto t = Clock::now();
        Params p{};
        p.ntris = ntris;
        p.vertices = r.upload(vertices, size_t(ntris) * 3);
        p.normals = r.upload(normals, size_t(ntris) * 6);
        p.materialIds = r.upload(ids, ntris);
        p.materials = r.upload(materials, size_t(nmats) * 4);
        p.lights = r.upload(lights, size_t(nlights) * 4);
        p.scene = r.upload(scene, 12);
        p.width = width;
        p.height = height;
        p.total = samples;
        p.bounces = bounces;
        p.nlights = nlights;
        p.seed = seed;
        const size_t imageBytes = size_t(width) * height * sizeof(float4);
        CUdeviceptr output = r.frameBuffer(imageBytes);
        p.image = reinterpret_cast<float4 *>(output);
        CU(cuMemsetD8Async(output, 0, imageBytes, r.stream));
        CUdeviceptr buffer = r.frameBuffer(sizeof(p));
        r.build(p);
        stats->build_ms = elapsed(t);
        t = Clock::now();
        r.trace(p, buffer);
        stats->trace_ms = elapsed(t);
        if (denoise) {
            t = Clock::now();
            output = r.filter(output, width, height);
            stats->denoise_ms = elapsed(t);
        }
        t = Clock::now();
        // Finish in display space after the optional linear HDR denoise.
        if (scene[10].w != 0) {
            p.image = reinterpret_cast<float4 *>(output);
            p.count = 0;
            CU(cuMemcpyHtoD(buffer, &p, sizeof(p)));
            OX(optixLaunch(r.pipeline, r.stream, buffer, sizeof(p), &r.sbt, width, height, 1));
            CU(cuStreamSynchronize(r.stream));
        }
        CU(cuMemcpyDtoH(image, output, imageBytes));
        stats->copy_ms = elapsed(t);
        if (session) {
            r.finishFrame();
            *session = active = renderer.release();
        }
        return 0;
    } catch (const std::exception &err) {
        std::snprintf(stats->error, sizeof(stats->error), "%s", err.what());
    } catch (...) {
        std::snprintf(stats->error, sizeof(stats->error), "Unexpected error in OptiX renderer");
    }
    return 1;
}
