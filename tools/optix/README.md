# CUDA/OptiX PNG Renderer

An experimental, optional path tracer for Bob stills. Bob evaluates the script
and tessellates its geometry on the CPU. NVIDIA OptiX builds the acceleration
structure and traces, denoises and tone maps the image on one CUDA device.
The normal Bob build, installer and `bob render` command are unchanged.

## Build

Use a 64-bit installation with the following dependencies.

- [Bob](../../README.md) on `PATH` (or set `BOB` to the executable path).
- A Turing or newer NVIDIA GPU, an [OptiX 9.1 compatible driver](https://forums.developer.nvidia.com/t/optix-9-1-release/354119)
  (R590 or newer) and a CUDA Toolkit with `nvcc` supported by that driver.
- CMake 3.20+, Ninja, a CUDA-compatible C++17 compiler, Python 3.10+ and pip.
- [OptiX 9.1 headers](https://github.com/NVIDIA/optix-dev/tree/v9.1.0).
  The commands below clone them next to the Bob checkout. If you already have
  the SDK, point `OPTIX_INCLUDE_DIR` at the directory containing `optix.h`.

**Windows.** Install Bob using `tools/install.ps1` in the default WSL distribution.
Build and run this tool in a native x64 Visual Studio developer shell with
Windows Python and the Windows CUDA Toolkit. The tool calls `~/.local/bin/bob`
inside WSL. To override it, set `BOB` to an absolute path inside that distribution.
A WSL driver can expose CUDA while lacking the OptiX entry point (error 7805).

**Linux.** Use the native NVIDIA driver with a working `libnvoptix.so.1` and
`libcuda.so.1`. Use a Python virtual environment if required by your distribution.

From the Bob repository root, with your Python environment active, run
the following commands. Substitute `python3` for `python` if needed.

```sh
git clone --branch v9.1.0 --depth 1 https://github.com/NVIDIA/optix-dev.git ../optix-dev
python -m pip install -r tools/optix/requirements.txt
cmake -S tools/optix -B tools/optix/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DOPTIX_INCLUDE_DIR=../optix-dev/include
cmake --build tools/optix/build
```

The build produces `bob_optix.dll` or `bob_optix.so` and `pathtrace.ptx`.
Keep these together and rebuild after updating the code. For an alternate
build directory, set `BOB_OPTIX_BUILD_DIR` to that trusted directory.

## Render

```sh
python tools/optix/bob_gpu.py --out gpu.png examples/rounded_edges.pipe
python tools/optix/bob_gpu.py --device 0 --size 1920x1080 --spp 128 --json --out gpu.png examples/rounded_edges.pipe
bob render --size 1920x1080 --spp 128 --out cpu.png examples/rounded_edges.pipe
```

- `--device` is the zero-based index after CUDA device visibility filtering.
  It defaults to 0. Device and build errors stop the command. There is no automatic CPU fallback.
- `--size` and `--spp` override the script. `--no-denoise` disables the OptiX HDR denoiser.
  Denoising is also disabled at 4096 samples per pixel and above.
- `--json` reports the actual GPU, settings, warnings and timings in milliseconds.
  `render_ms` covers acceleration structure build, tracing, optional denoising,
  tone mapping and image transfer. `elapsed_ms` also includes scene evaluation,
  packing, driver initialization and PNG encoding. Measure the full command
  externally to include Python startup and imports. Tiny previews can be faster
  on the CPU. The first GPU render may also incur PTX compilation.
- The output is an RGB PNG. A successful render replaces the destination.
  Use `bob render` for animations, GIFs and Y4M.

## Scene Support

The tool invokes `bob eval --json --scene` in a temporary directory, with a
120-second timeout. As with `--scene`, prefix helpers and cutters with `_` to
hide them. All other named solids are visible. The reader expects Bob's own GLB
layout. It wraps setting expressions with temporary `print` calls to recover
values missing from GLB. The original script stays untouched. Redefining
`print` can prevent this step.

Supported features include perspective and orthographic cameras, depth of
field, metallic and rough materials, emission, rounded edges, a ground plane,
point, area, spot and sun lights, gradient skies and ACES, AgX, filmic and linear
tone curves. The GPU uses different sampling and denoising algorithms. Even
supported scenes can differ from the CPU reference.

Procedural shaders and textures use flat material colors. Glass, alpha shadows,
coatings and ground materials are approximate. HDRI and physical skies use a
gradient. Effects such as subsurface scattering, wear, fog, bloom and lens
imperfections are omitted. Check warnings and compare with the CPU renderer
when appearance matters. Warnings do not cover every possible difference.

## Tests

Run the reader, buffer and error checks with Bob and the Python dependencies.

```sh
python -m unittest discover -s tools/optix -v
```

To include device selection, real PNG output and denoising checks, set
`BOB_TEST_OPTIX=1` in the environment before running the same command
(`export BOB_TEST_OPTIX=1` in Bash or `$env:BOB_TEST_OPTIX='1'` in PowerShell).
These tests require a built renderer and a compatible GPU.
