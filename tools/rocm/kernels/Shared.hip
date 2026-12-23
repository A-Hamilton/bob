// Bob ROCm/HIP. Scene buffers use arrays of 16-byte vectors shared with Rust.
#pragma once

typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define BOB_PI 3.14159265358979323846f
#define BOB_DEV __device__ __forceinline__

// Workgroup shape of the trace kernel; the traversal stack in LDS is laid out for BOB_BLOCK lanes.
#define BOB_BX 8
#define BOB_BY 8
#define BOB_BLOCK (BOB_BX * BOB_BY)
#define BOB_STACK 32

struct F2 {
    float x, y;
    __host__ __device__ F2() : x(0.0f), y(0.0f) {}
    __host__ __device__ F2(float a, float b) : x(a), y(b) {}
};

struct F3 {
    float x, y, z;
    __host__ __device__ F3() : x(0.0f), y(0.0f), z(0.0f) {}
    __host__ __device__ F3(float v) : x(v), y(v), z(v) {}
    __host__ __device__ F3(float a, float b, float c) : x(a), y(b), z(c) {}
};

struct F4 {
    float x, y, z, w;
    __host__ __device__ F4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
    __host__ __device__ F4(float v) : x(v), y(v), z(v), w(v) {}
    __host__ __device__ F4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    __host__ __device__ F4(F3 v, float d) : x(v.x), y(v.y), z(v.z), w(d) {}
};

BOB_DEV F3 operator+(F3 a, F3 b) { return F3(a.x + b.x, a.y + b.y, a.z + b.z); }
BOB_DEV F3 operator-(F3 a, F3 b) { return F3(a.x - b.x, a.y - b.y, a.z - b.z); }
BOB_DEV F3 operator-(F3 a) { return F3(-a.x, -a.y, -a.z); }
BOB_DEV F3 operator-(float s, F3 a) { return F3(s - a.x, s - a.y, s - a.z); }
BOB_DEV F3 operator+(F3 a, float s) { return F3(a.x + s, a.y + s, a.z + s); }
BOB_DEV F3 operator-(F3 a, float s) { return F3(a.x - s, a.y - s, a.z - s); }
BOB_DEV F3 operator*(F3 a, F3 b) { return F3(a.x * b.x, a.y * b.y, a.z * b.z); }
BOB_DEV F3 operator*(F3 a, float s) { return F3(a.x * s, a.y * s, a.z * s); }
BOB_DEV F3 operator*(float s, F3 a) { return a * s; }
BOB_DEV F3 operator/(F3 a, F3 b) { return F3(a.x / b.x, a.y / b.y, a.z / b.z); }
BOB_DEV F3 operator/(F3 a, float s) { return F3(a.x / s, a.y / s, a.z / s); }
BOB_DEV F3 operator/(float s, F3 a) { return F3(s / a.x, s / a.y, s / a.z); }
BOB_DEV F3& operator+=(F3& a, F3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
BOB_DEV F3& operator-=(F3& a, F3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
BOB_DEV F3& operator*=(F3& a, F3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; return a; }
BOB_DEV F3& operator*=(F3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }
BOB_DEV F3& operator/=(F3& a, float s) { a.x /= s; a.y /= s; a.z /= s; return a; }
BOB_DEV F3 operator-(F3 a, F2 b) { return F3(a.x - b.x, a.y - b.y, a.z); }

BOB_DEV F2 operator+(F2 a, F2 b) { return F2(a.x + b.x, a.y + b.y); }
BOB_DEV F2 operator-(F2 a, F2 b) { return F2(a.x - b.x, a.y - b.y); }
BOB_DEV F2 operator*(F2 a, float s) { return F2(a.x * s, a.y * s); }
BOB_DEV F2 operator*(F2 a, F2 b) { return F2(a.x * b.x, a.y * b.y); }
BOB_DEV F2 operator/(F2 a, F2 b) { return F2(a.x / b.x, a.y / b.y); }

BOB_DEV float dot(F3 a, F3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
BOB_DEV F3 cross(F3 a, F3 b) { return F3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
BOB_DEV float length(F3 a) { return sqrtf(dot(a, a)); }
BOB_DEV F3 unit(F3 v) { return v * rsqrtf(fmaxf(dot(v, v), 1e-30f)); }
BOB_DEV float max3(F3 v) { return fmaxf(fmaxf(v.x, v.y), v.z); }
BOB_DEV float lum(F3 c) { return dot(c, F3(0.2126f, 0.7152f, 0.0722f)); }
BOB_DEV F3 mix(F3 a, F3 b, float t) { return F3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t); }
BOB_DEV float mixf(float a, float b, float t) { return a + (b - a) * t; }
BOB_DEV float saturate(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }
BOB_DEV F3 saturate3(F3 v) { return F3(saturate(v.x), saturate(v.y), saturate(v.z)); }
BOB_DEV float clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
BOB_DEV F3 clamp3(F3 v, float a, float b) { return F3(clampf(v.x, a, b), clampf(v.y, a, b), clampf(v.z, a, b)); }
BOB_DEV F2 clamp2(F2 v, F2 lo, F2 hi) { return F2(clampf(v.x, lo.x, hi.x), clampf(v.y, lo.y, hi.y)); }
BOB_DEV F2 fract2(F2 v) { return F2(v.x - floorf(v.x), v.y - floorf(v.y)); }
BOB_DEV float fractf(float x) { return x - floorf(x); }
BOB_DEV float smoothstepf(float e0, float e1, float x) { float t = saturate((x - e0) / (e1 - e0)); return t * t * (3.0f - 2.0f * t); }
BOB_DEV F3 vexp(F3 v) { return F3(expf(v.x), expf(v.y), expf(v.z)); }
BOB_DEV F3 vlog(F3 v) { return F3(logf(v.x), logf(v.y), logf(v.z)); }
BOB_DEV F3 vsqrt(F3 v) { return F3(sqrtf(v.x), sqrtf(v.y), sqrtf(v.z)); }
BOB_DEV F3 vpow(F3 a, float b) { return F3(powf(a.x, b), powf(a.y, b), powf(a.z, b)); }
BOB_DEV F3 vpow(F3 a, F3 b) { return F3(powf(a.x, b.x), powf(a.y, b.y), powf(a.z, b.z)); }
BOB_DEV F3 vabs(F3 v) { return F3(fabsf(v.x), fabsf(v.y), fabsf(v.z)); }
BOB_DEV F3 vmax(F3 v, float s) { return F3(fmaxf(v.x, s), fmaxf(v.y, s), fmaxf(v.z, s)); }
BOB_DEV F3 vmin(F3 v, float s) { return F3(fminf(v.x, s), fminf(v.y, s), fminf(v.z, s)); }
BOB_DEV F3 vmax3(F3 a, F3 b) { return F3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
BOB_DEV F3 vmin3(F3 a, F3 b) { return F3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
BOB_DEV float get3(F3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
BOB_DEV void set3(F3& v, int i, float s) { if (i == 0) v.x = s; else if (i == 1) v.y = s; else v.z = s; }
BOB_DEV float ch4(float4 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
BOB_DEV F2 f2(float a, float b) { return F2(a, b); }
BOB_DEV F2 xy(F3 v) { return F2(v.x, v.y); }
BOB_DEV F3 xyz(float4 v) { return F3(v.x, v.y, v.z); }
BOB_DEV float4 f4(F3 v, float w) { return make_float4(v.x, v.y, v.z, w); }

BOB_DEV void onb(F3 n, F3& t, F3& b) {
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float h = n.x * n.y * a;
    t = F3(1.0f + s * n.x * n.x * a, s * h, -s * n.x);
    b = F3(h, s + n.y * n.y * a, -n.y);
}

struct RawMat {
    float4 color;       // xyz linear base, w alpha
    float4 secondary;   // xyz color2, w shader_scale
    float4 emission;    // xyz emissive * emission_strength, w lit
    float4 pbr;         // metallic, roughness, transmission, ior
    float4 finish;      // clearcoat, sheen, aniso, depth
    float4 pattern;     // sk as float, bump, snow, tscale
    float4 fx;          // round, wear, dirt, sss
    float4 edge;        // xyz edge tint
    float4 tex;         // xyz bbox centre, w half-height
    float4 sssRadius;
    float4 sssColor;
    uint4 images;       // 1-based colour, roughness, bump; zero = none
};

struct Mat {
    F3 base;
    float metallic, rough, transmission, ior, clearcoat, sheen;
    F3 emit;
    float alpha, cc_a;
    F3 edge;
    float asp;
    bool lam;
};

struct Light {
    float4 pos;       // w type 0 point, 1 spot, 2 area, 3 sun
    float4 dir;       // w size
    float4 tangent;   // w radius
    float4 bitangent; // w cos_max
    float4 color;     // w power
    float4 le;        // w camera
    float4 cone;      // cos_out, cos_in, unused, unused
};

struct World {
    float4 top;       // w strength
    float4 horizon;   // w physical
    float4 bottom;    // w fog density
    float4 sun;       // xyz sun_dir, w sun_strength
    float4 glow;      // w glow_height
    float4 fog;       // xyz fog_color, w fog_height
    float4 hdri;      // x rotation radians, y unused, z unused, w unused
    uint4 image;      // width (0 = no HDRI), height, pixel offset, unused
};

struct Config {
    float4 pos;     // w tan_half
    float4 forward; // w ortho_h (zero for perspective)
    float4 right;   // w aperture
    float4 up;      // w focus
    float4 params;  // ground z, clamp, pixel angle, emitter total
    uint4 frame;    // width, height, samples, bounces
    uint4 counts;   // ground material (0xffffffff = none), lights, emitters, triangles
    uint4 options;  // seed low, seed high, all opaque, unused
    World world;
};

struct ImageInfo { u32 width, height, offset, reserved; };
struct Emitter { u32 tri; float cdf; float lum; float pad; }; // tri = leaf slot of the emissive triangle
struct Output { float4 color; float4 albedo; float4 normal; }; // color.w = luminance second moment
struct Attr { float4 n0, n1, n2; }; // n0.w = bitcast material index, n1.w = bitcast edge index
struct LightSample { F3 wi; float dist; F3 radiance; float pdf; }; // dist <= 0 if invalid, radiance pre-divided by pdf
// Inner nodes hold both child boxes inline (c0 = left, c1 = right); leaves (meta.z > 0) hold
// triangles [meta.x, meta.x + meta.z) and keep their own bounds in c0.
struct alignas(64) BvhNode { float c0lo[3], c0hi[3], c1lo[3], c1hi[3]; uint4 meta; };
