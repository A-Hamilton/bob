# Bob on ROCm/HIP (experimental)

Build a native Linux x86-64 command that renders Bob scenes on an AMD GPU through HIP (ROCm).
Bob's Rattle sources, its Bazel build, proofs and release binary stay as they are.
Tested on RDNA 3: AMD Radeon RX 7900 XTX (`gfx1100`), ROCm 7.2, Ubuntu 24.04 under WSL 2.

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

`build.py` compiles `bridge.hip` with `hipcc` for the architecture `rocminfo` reports (`gfx1100`
here) or the one in `BOB_ROCM_ARCH`, translates Bob's modules to Rust in a temporary directory
(through `tools/metal/compat.py`), applies the same command-line wiring as the Metal build and
links `target/bob-rocm`. Nothing is installed; the build directory is removed.

The executable selects ROCm by default. Use `--gpu` or `--cpu` with `render` or `eval`
(equivalently `--device rocm`, `--device hip`, `--device gpu` or `--device cpu`).
A GPU failure returns an error: `ROCm: ... (use --cpu for the reference renderer)`.
The render statistics name the backend, device and timings:

```text
render backend=rocm 1280x720 spp=128 bounces=8 tris=27904 lights=1 device="AMD Radeon RX 7900 XTX (gfx1100)" as=542.958ms trace=6520.132ms finish=0.126ms
```

## What runs where

- Bob evaluates the `.pipe` script on the CPU. Modeling, mesh checks, normals, lights, camera and
  file encoding stay there, exactly as in the Linux binary and the Metal build.
- [gpu.rs](gpu.rs) packs the evaluated scene into the buffers described in
  [kernels/Shared.hip](kernels/Shared.hip) and builds a single-precision BVH on the host: median
  split over the triangle centroids, leaves of four triangles.
- [bridge.hip](bridge.hip) uploads the buffers, launches the kernels and reads RGBA back.
  [kernels/](kernels) is a port of `tools/metal/shaders`: random numbers, BSDF, materials
  (procedural shaders, photo textures, wear), lights, sky, HDRI, fog, intersection and multi-hit
  visibility, the path integrator, the variance-guided denoiser, resolve, bloom, lens effects and
  tone mapping. The visibility test follows the CPU's rule for media with an absorption depth
  (water), so sunlight past the critical angle still reaches a pond bed.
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

`--all` adds the frame pipeline checks (ordered frames, failing stages, oversized bloom), sky and
camera-lens comparisons, the 32 benchmark parts against Bob's recorded reports, every example whose
assets are available, and [house.pipe](house.pipe). The six `.hdr` examples are skipped until
their assets are fetched (`bench/photoreal/fetch_hdr.sh`, `examples/textures/fetch.sh`).

`--benchmark` times both backends on fresh processes, CPU and ROCm alternating, including startup
and PNG output, and reports MAE and PSNR of the last pair.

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
  ray tracing unit in use. Primary and shadow rays re-enter the BVH from the root.
- **Single precision.** Thin surfaces, distant coordinates and grazing refraction can differ from
  the CPU path. Water and glass scenes have lower PSNR than plain diffuse scenes; all examples stay
  above the 33 dB / MAE 2 acceptance line of `check.py`.
- **No geometry cache.** `as=` reports host upload time (buffers, textures, BVH). Every animation
  frame uploads again.
- **Bloom limit.** Like Metal, images taller than 16,384 rows with bloom are rejected; use
  `render(bloom=0)` or `--cpu`.
- **One architecture per build.** Set `BOB_ROCM_ARCH` to another target such as `gfx1101` or
  `gfx1102`; other HIP agents were not tested. Only tested with ROCm 7.2 in WSL 2 on `gfx1100`.
