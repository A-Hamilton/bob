// A driver library without a card, for the checks: the calls of CUDA and of HIP that bridge.rs makes,
// carried out by running the same kernels as ordinary C++ on the CPU. It shows that the kernels are
// right and that the calls fit together. It cannot show that a real card's compiler and driver agree.
//   F="-std=c++17 -O2 -fPIC -fno-strict-aliasing -Iinclude"; clang++ $F -DBOB_FUR -c standin.cpp -o fur.o
//   clang++ $F -DBOB_FUR -DBOB_AIR -c standin.cpp -o air.o; clang++ $F -shared standin.cpp fur.o air.o -o libstandin.so
//   BOB_GPU_LIB=$PWD/libstandin.so bob-gpu render --gpu ...      (BOB_GPU_API=hip for the other half)
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "kernels.cpp"

// One group of 64 lanes.
typedef void (*Kernel)(const void *, unsigned, unsigned);
template <void f(Job)> static void group(const void *job, unsigned x, unsigned y) {
    for (LANE = 0, GROUP = uint2(x, y); LANE < 64; ++LANE) f(*(const Job *)job);
}
extern const Kernel trace_fur, trace_air[4];
#if defined(BOB_AIR)  // the third object: the kernels for scenes with weather
const Kernel trace_air[4] = {group<bob_trace>, group<bob_flakes>, group<bob_strew>, group<bob_fall>};
#elif defined(BOB_FUR)  // the second: the one for scenes with fur
const Kernel trace_fur = group<bob_trace>;
#else
#define K(name) {#name, group<name>}
static const std::map<std::string, Kernel> kernels = {
    K(bob_trace), K(bob_prepare), K(bob_paint), K(bob_filter), K(bob_resolve), K(bob_bloom_start), K(bob_bloom_pass),
    K(bob_finish), K(bob_moment),
};
static std::map<char *, size_t> blocks;
static std::mutex lock;

#define API extern "C" __attribute__((visibility("default"))) int
#undef device
#undef thread
#undef kernel

// A copy must lie within one block, as on a card.
static bool inside(char *p, size_t n) {
    std::lock_guard<std::mutex> g(lock);
    auto i = blocks.upper_bound(p);
    return i != blocks.begin() && (--i, p + n <= i->first + i->second);
}
static int start(unsigned) { return 0; }
// BOB_STANDIN_CARDS is how many there are.
static int count(int *n) {
    const char *t = getenv("BOB_STANDIN_CARDS");
    return *n = t ? atoi(t) : 1, 0;
}
static int name(char *s, int n, int) { return snprintf(s, n, "stand-in on the CPU, not a card"), 0; }
// BOB_STANDIN_MB is how much it has: 8 GB without.
static size_t room() {
    const char *t = getenv("BOB_STANDIN_MB");
    return size_t(t ? atoi(t) : 8192) << 20;
}
static int memory(size_t *n, int) { return *n = room(), 0; }
static int attribute(int *v, int, int) { return *v = 1, 0; }
static int version(int *v) { return *v = 12040, 0; }
static int function(Kernel *f, void *, const char *s) {
    if (!strcmp(s, "bob_trace_fur")) return *f = trace_fur, 0;
    const char *air[4] = {"bob_trace_air", "bob_flakes", "bob_strew", "bob_fall"};
    for (int i = 0; i < 4; ++i)
        if (!strcmp(s, air[i])) return *f = trace_air[i], 0;
    auto i = kernels.find(s);
    return i == kernels.end() ? 500 : (*f = i->second, 0);
}
static size_t used() {
    size_t n = 0;
    for (auto &b : blocks) n += b.second;
    return n;
}
static int info(size_t *free, size_t *all) {
    std::lock_guard<std::mutex> g(lock);
    return *all = room(), *free = *all - used(), 0;
}
static int alloc(char **p, size_t n) {
    if (!n) return 1;
    {
        std::lock_guard<std::mutex> g(lock);
        if (used() + n > room()) return 2;
    }
    *p = (char *)aligned_alloc(256, (n + 255) & ~size_t(255));
    memset(*p, 0xc5, n);  // a card's memory is not cleared either
    std::lock_guard<std::mutex> g(lock);
    blocks[*p] = n;
    return 0;
}
static int release(char *p) {
    std::lock_guard<std::mutex> g(lock);
    if (!blocks.erase(p)) return 1;
    free(p);
    return 0;
}
static int upload(char *to, const void *from, size_t n) { return inside(to, n) ? memcpy(to, from, n), 0 : 1; }
static int download(void *to, char *from, size_t n) { return inside(from, n) ? memcpy(to, from, n), 0 : 1; }
static int launch(Kernel f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned,
                  void *, void **args, void **) {
    if (gz != 1 || bx != 64 || by != 1 || bz != 1) return 1;
    Job job;
    memcpy((void *)&job, args[0], sizeof job);
    const char *t = getenv("BOB_STANDIN_THREADS");
    unsigned n = t ? atoi(t) : std::thread::hardware_concurrency();
    std::atomic<unsigned> next{0};
    auto work = [&] {
        for (unsigned y; (y = next++) < gy;)
            for (unsigned x = 0; x < gx; ++x)
                f(&job, x, y);
    };
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < n; ++i) pool.emplace_back(work);
    work();
    for (auto &p : pool) p.join();
    return 0;
}
// BOB_STANDIN_FAIL is what every wait gives, as a card that was reset.
static int nothing() {
    const char *t = getenv("BOB_STANDIN_FAIL");
    return t ? atoi(t) : 0;
}

// The same calls under both makers' names.
#define BOTH(cu, hip, f, args, ...) API cu args { return f(__VA_ARGS__); } API hip args { return f(__VA_ARGS__); }
BOTH(cuInit, hipInit, start, (unsigned a), a)
BOTH(cuDeviceGetCount, hipGetDeviceCount, count, (int *n), n)
BOTH(cuDeviceGetName, hipDeviceGetName, name, (char *s, int n, int d), s, n, d)
BOTH(cuDeviceTotalMem_v2, hipDeviceTotalMem, memory, (size_t *n, int d), n, d)
BOTH(cuDeviceGetAttribute, hipDeviceGetAttribute, attribute, (int *v, int a, int d), v, a, d)
BOTH(cuDriverGetVersion, hipRuntimeGetVersion, version, (int *v), v)
BOTH(cuModuleGetFunction, hipModuleGetFunction, function, (Kernel *f, void *m, const char *s), f, m, s)
BOTH(cuMemGetInfo_v2, hipMemGetInfo, info, (size_t *free, size_t *all), free, all)
BOTH(cuMemAlloc_v2, hipMalloc, alloc, (char **p, size_t n), p, n)
BOTH(cuMemFree_v2, hipFree, release, (char *p), p)
BOTH(cuMemcpyHtoD_v2, hipMemcpyHtoD, upload, (char *a, const void *b, size_t n), a, b, n)
BOTH(cuMemcpyDtoH_v2, hipMemcpyDtoH, download, (void *a, char *b, size_t n), a, b, n)
BOTH(cuLaunchKernel, hipModuleLaunchKernel, launch,
     (Kernel f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned m, void *s, void **a, void **e),
     f, gx, gy, gz, bx, by, bz, m, s, a, e)
BOTH(cuCtxSynchronize, hipDeviceSynchronize, nothing, ())
API hipSetDevice(int) { return 0; }
API hipModuleLoadData(void **m, const void *p) { return *m = 0, memcmp(p, "__CLANG_OFFLOAD_BUNDLE__", 24) ? 200 : 0; }
API cuCtxSetCurrent(void *) { return 0; }
API cuDevicePrimaryCtxRetain(void **c, int) { return *c = 0, 0; }
API cuDevicePrimaryCtxSetFlags_v2(int, unsigned) { return 0; }
API cuModuleLoadDataEx(void **m, const void *p, unsigned, const int *, void **) {
    return *m = 0, strstr((const char *)p, ".entry bob_trace") ? 0 : 200;
}
#endif
