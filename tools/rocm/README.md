# Bob on ROCm/HIP (experimental)

Build a native Linux x86-64 command that renders Bob scenes on an AMD GPU through HIP (ROCm).
Bob's Rattle sources, its Bazel build, proofs and release binary stay as they are.
Tested on RDNA 3: AMD Radeon RX 7900 XTX (`gfx1100`), ROCm 7.2, Ubuntu 24.04 under WSL 2.
The kernels are plain HIP C++ with no wave intrinsics or architecture-specific code, so the same
sources also compile RDNA 4 targets (`gfx1200`, `gfx1201`) into the binary; those are untested on
hardware.

## Quick start

Prerequisites: Linux x86-64 with ROCm 7.x (`hipcc`, `rocminfo` on `PATH`) and a supported AMD GPU.
On Windows, install ROCm inside WSL (the GPU is exposed through `/dev/dxg`; `/dev/kfd` is not needed).
Rust (`rustc`, e.g. from rustup) and Python 3. The build was tested with Rust 1.100.

```sh
source ~/.cargo/env        # when rustup installed rustc there
python3 tools/rocm/build.py
target/bob-rocm devices
target/bob-rocm render --out target/house.png tools/rocm/house.pipe
target/bob-rocm render --cpu --out target/house_cpu.png tools/rocm/house.pipe
```

`build.py` compiles `bridge.hip` with `hipcc` for every GPU architecture `rocminfo` reports
(`gfx1100` here) or for the list in `BOB_ROCM_ARCH` (space or comma separated, e.g.
`BOB_ROCM_ARCH="gfx1100 gfx1200 gfx1201"` builds one fat binary), translates Bob's modules to Rust
in a temporary directory (through `tools/metal/compat.py`), applies the same command-line wiring as
the Metal build and links `target/bob-rocm`. Nothing is installed; the build directory is removed.

The executable selects ROCm by default. Use `--gpu` or `--cpu` with `render` or `eval`
(equivalently `--device rocm`, `--device hip`, `--device gpu` or `--device cpu`).
A GPU failure returns an error: `ROCm: ... (use --cpu for the reference renderer)`.
The render statistics name the backend, device and timings:

```text
render backend=rocm 1280x720 spp=128 bounces=8 tris=27904 lights=1 device="AMD Radeon RX 7900 XTX (gfx1100)" as=516.284ms trace=1174.459ms finish=1.124ms
```

## What runs where

- Bob evaluates the `.pipe` script on the CPU. Modeling, mesh checks, normals, lights, camera and
  file encoding stay there, exactly as in the Linux binary and the Metal build.
- [gpu.rs](gpu.rs) packs the evaluated scene into the buffers described in
  [kernels/Shared.hip](kernels/Shared.hip) and builds a single-precision binned-SAH BVH on the host
  (8 bins, leaves of four; median split only when all centroids coincide, and a balanced rebuild if
  SAH would exceed 28 levels). Nodes are 64 bytes, one aligned cache line: both child boxes inline
  as six floats each, so one node load tests both children. Vertices `(p0, e1, e2)` and shading
  attributes are stored in leaf order with no index indirection (the leaf slot is the triangle
  index everywhere in the kernels).
- [bridge.hip](bridge.hip) uploads the buffers, launches the kernels and reads RGBA back.
  [kernels/](kernels) is a port of `tools/metal/shaders`: random numbers, BSDF, materials
  (procedural shaders, photo textures, wear), lights, sky, HDRI, fog, intersection and visibility,
  the path integrator, the variance-guided denoiser, resolve, bloom, lens effects and tone mapping.
- Shadow rays walk the BVH once: the first opaque hit blocks the ray, otherwise each see-through
  surface's pass-through (alpha, transmission, Fresnel, absorption) multiplies into the
  transmittance, order-free as in the CPU's shadow traversal. Media with an absorption depth use
  the CPU's Fresnel rule, so sunlight past the critical angle still reaches a pond bed;
  transmission applies the `1 / eta^2` radiance factor and dielectric sampling uses the bumped
  material normal.
- Traversal precomputes the inverse ray direction once per ray, uses a branchless slab test and
  pushes the farther child first so nearer nodes pop first, for closest-hit and shadow walks.
  The stack is one u64 per entry (node index | entry distance bits), 32 entries.
- Samples accumulate in batches and large frames are tiled like on Metal.
- `render(transparent=true)` frames use the CPU path: the GPU computes no alpha coverage.
- Animated frames overlap scene evaluation, GPU rendering and PNG writing on three threads
  ([frames.rs](frames.rs)); scenes are uploaded and the BVH is rebuilt for every frame.

## Checks

```sh
python3 tools/rocm/check.py
python3 tools/rocm/check.py --all
python3 tools/rocm/check.py --benchmark
```

The quick check compares the CPU and ROCm renders of `examples/material_spheres.pipe` (MAE, PSNR,
repeatability), checks the geometry cases from [#34](https://github.com/bndrwe/bob/issues/34), the
transparent shadow test with 64 crossings, and a three-frame animation.

`--all` adds the frame pipeline checks (ordered frames, failing stages, oversized bloom), sky,
camera-lens, submerged-emitter (`inside`) and rippled-glass (`ripple`) comparisons, the 32
benchmark parts against Bob's recorded reports, every example whose assets are available, and
[house.pipe](house.pipe). The six `.hdr` examples are skipped until their assets are fetched
(`bench/photoreal/fetch_hdr.sh`, `examples/textures/fetch.sh`). `inside` and `ripple` match the CPU
byte for byte (MAE 0, PSNR inf) on the RX 7900 XTX.

`--benchmark` times both backends on fresh processes, CPU and ROCm alternating, including startup
and PNG output, and reports MAE and PSNR of the last pair.

## Performance

Measured on Ryzen 9 7950X3D (32 threads) + Radeon RX 7900 XTX, ROCm 7.2 in WSL 2. GPU `trace=` times
are medians of fresh processes; the binaries were run alternately to cancel clock drift. On top of
the first commit: single-walk visibility, 64-byte nodes and the packed 32-entry stack gave 1.73x;
popping nearer shadow-ray children first gave another 1.03x; compiling the kernels with
`-funsafe-math-optimizations` (reassociation and fast reciprocal, without `-ffinite-math-only`)
gave another 1.13x. `-fgpu-approx-transcendentals` and `-O2` were neutral on top and are not used.

| Scene | first commit | current | speed-up |
|---|---|---|---|
| `material_spheres` 640x360, 16 spp | 110.4 ms | 42.9 ms | 2.57x |
| `interior_table` 640x360, 16 spp | 476.7 ms | 103.2 ms | 4.62x |
| `pond` 640x360, 16 spp | 205.2 ms | 78.6 ms | 2.61x |
| `house` 960x540, 48 spp | 1578.1 ms | 234.8 ms | 6.72x |
| total | 2370.3 ms | 459.5 ms | 5.16x |

`tools/rocm/house.pipe` at 1280x720, 128 spp: ROCm 1.9 s wall (GPU trace 1.09 s, upload and BVH
0.55 s; the first GPU operation in a fresh WSL process itself costs about 0.5 s) against 10.9 s
wall on the 32-thread CPU; the images differ by MAE 0.39 (42.2 dB PSNR). The examples at 257x157,
12 spp stay between 43 and 99 dB PSNR; `inside`, `ripple`, `sky` and `furnace_test` match the CPU
byte for byte, and the checked scenes stay within the same image metrics as before the fast-math
flag.

## The test house

[house.pipe](house.pipe) is a small architectural scene built for this backend: white plaster
walls, a dark flat roof, glazed front and side windows with an aluminium frame grid, a warm lit
interior (area light, pendants, floor lamp, table, sofa), a front door with sconce, a cedar deck
with two cushioned loungers and a pergola with table and benches, a raised reflecting pool with
ripple water, stepping stones, procedural grass and noise-barked trees with leaf canopies under a
physical golden-hour sky. [house.png](house.png) is the ROCm render at 1280x720, 128 spp.

## Limits

- **Experimental, like Metal.** `compat.py` translates Rattle to Rust 2021; the proofs do not
  extend to this build. `portable_simd` is enabled with `RUSTC_BOOTSTRAP=1` on stable `rustc`.
- **Software ray tracing.** Intersection is a BVH traversal in the kernel; there is no hardware
  ray tracing in use, so RDNA 4's ray tracing accelerators are not used either.
- **Single precision.** Thin surfaces, distant coordinates and grazing refraction can differ from
  the CPU path. Kernels use `-funsafe-math-optimizations` (reassociation, fast reciprocal; NaN and
  infinity checks are kept), so last-bit sums can differ from a strict CPU run. Water and glass
  scenes have lower PSNR than plain diffuse scenes; all examples stay above the 33 dB / MAE 2
  acceptance line of `check.py`.
- **No geometry cache.** `as=` reports host upload time (buffers, textures, BVH). Every animation
  frame uploads again; HIP's allocator makes later frames cheap (~2 ms upload in animations).
- **Traversal stack.** 32 entries; the host guards the BVH to at most 28 levels (balanced rebuild
  otherwise) and rejects a scene whose balanced tree would still not fit.
- **Bloom limit.** Like Metal, images taller than 16,384 rows with bloom are rejected; use
  `render(bloom=0)` or `--cpu`.
- **Architectures.** The build auto-detects the architectures `rocminfo` reports or takes a list in
  `BOB_ROCM_ARCH`; each target adds compile time. Only `gfx1100` with ROCm 7.2 in WSL 2 was tested
  on hardware; `gfx1200` / `gfx1201` compile into the same binary but were not run on RDNA 4.
