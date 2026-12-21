# Bob on Metal (experimental)

Build a native Apple Silicon command that renders Bob scripts with Metal ray tracing.
The Linux binary and Bazel targets stay as they are. On Apple Silicon, `tools/install.sh` runs
this build and installs the result as `bob` when `BOB_NATIVE=1` is set or Docker is missing.

## Quick start

Use an Apple Silicon Mac with macOS 13 or later and a GPU that supports Metal ray tracing.
The build needs Xcode Command Line Tools with a recent macOS SDK, arm64 Python 3.9+
and a recent stable Rust compiler with its `aarch64-apple-darwin` standard library.
The build was tested with Rust 1.88, 1.98 and 1.99 on macOS 27.
Run these commands from the Bob checkout.

```sh
python3 tools/metal/build.py
target/bob-metal devices
target/bob-metal render --out target/spheres.png examples/material_spheres.pipe
target/bob-metal render --cpu --out target/cpu.png examples/material_spheres.pipe
```

The build writes one executable and downloads nothing. The executable embeds the shaders.
Metal compiles them at runtime and reuses the pipeline states across animation frames.
The first run can take longer. On small previews, CPU rendering may be faster.

This executable selects Metal by default. Use `--gpu` or `--cpu` with `render` or `eval`.
The equivalent device flags are `--device metal` and `--device cpu`. A Metal failure returns an error.
The render statistics include the backend and device timings. The total elapsed time also
includes scene evaluation and file I/O.

```sh
target/bob-metal eval --json --scene --out target/scene.glb --render target/scene.png examples/threejs_scene.pipe
target/bob-metal render --out target/swing.gif examples/animation.pipe
```

## Live view

```sh
target/bob-metal view examples/material_spheres.pipe
```

`view` opens a window that renders the script with the same Metal path tracer, so it shows
what a final render gives. Saving the script, or a `.hdr`, `.obj` or `.stl` file it names,
evaluates it again within about 30 ms and keeps the camera where it was. Errors and warnings
appear over the image. While the camera moves, the window lowers resolution and samples to
hold about 30 fps on the current machine and scene. When it stops, short passes at full
resolution add up to at least 256 samples, so a new gesture waits for one pass at most.

By default a left drag orbits around the point under the cursor, the middle or right button
or shift with a left drag pans, and the scroll wheel or a pinch zooms toward the cursor.
`c` returns to the script's camera, `f` frames every part and `r` reloads. The bindings,
speeds and directions live in `~/.config/bob/view.conf`, written with the defaults on first
run and read again when saved. When the camera goes below the ground plane, the ground is
left out so the model can be seen from below. [view.rs](view.rs) holds the loop and camera,
[View.m](View.m) the AppKit window, and [view.patch](view.patch) adds the command to the CLI.

## What runs where

Bob evaluates the original `.pipe` script on the CPU. The CPU handles modeling, mesh checks,
triangulation, normals and file encoding. The renderer passes the evaluated camera, materials,
lights, texture data and geometry directly to Metal. There is no GLB round trip.

Metal builds a triangle acceleration structure, traces paths, samples direct lighting and handles
glass, subsurface scattering, procedural materials, photo textures and HDR environments. The GPU
also runs the guided denoiser, bloom, lens effects and tone mapping. Samples are accumulated in
batches and large frames are split into tiles. Glass and alpha surfaces use transmissive shadow
rays. `render(transparent=true)` frames use the CPU path, since Metal computes no
alpha coverage. Metal uses single precision, so thin surfaces, distant coordinates and grazing reflections
can differ from the CPU path. Keep small parts near the origin or use `--cpu` for those scenes.
The bloom filter's radius scales with height. Above 16,384 rows, use `render(bloom=0)` or
`--cpu` to avoid an excessively long GPU pass.

## How it builds

This is an experimental, unproved build. [compat.py](compat.py) adapts Bob's current Rattle
modules and kernel to Rust 2021 in a temporary directory. It removes proof annotations and
adapts the numeric casts, thread joins and a few standard library calls. Rust runtime checks
remain in place. Rattle's formal guarantees do not extend to this build.

[dispatch.patch](dispatch.patch) wires the temporary CLI and renderer into [gpu.rs](gpu.rs)
after scene preparation, before the CPU sampling loop. The GPU path skips CPU BVH construction.
[Bridge.m](Bridge.m) owns Metal buffers and submits the work. [Shared.metal](shaders/Shared.metal)
describes the buffer layout. No generated sources are checked in. If the Rattle syntax or the
integration points change, update the adapter or patch and rerun the checks below.

## Checks and timings

```sh
python3 tools/metal/check.py
MTL_DEBUG_LAYER=1 python3 tools/metal/check.py --all
BOB="$PWD/target/bob-metal" python3 tools/mcp/test_mcp.py
python3 tools/metal/check.py --benchmark
```

The quick check exercises the geometry cases from [#34](https://github.com/Bndrwe/bob/issues/34),
a repeated denoised render, shadows behind transparent objects and a three-frame animation.
`--all` compares the parts in `bench/tasks` with Bob's recorded topology and volume, then
compares CPU and Metal output on the examples. It lists any scenes skipped for missing assets.
To include those scenes, run `bash bench/photoreal/fetch_hdr.sh` and
`bash examples/textures/fetch.sh` first. The photo converter needs Pillow.

`--benchmark` measures both backends in this executable. It reports the median of three fresh
processes per backend after one warm-up each, alternating order and including PNG output. It
also reports mean absolute error in 8-bit RGB levels and peak signal-to-noise ratio on the last
pair of images. These are native Mac CPU/GPU comparisons. They do not measure Linux or emulation.
