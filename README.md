# bob

A 3D modeling, lighting and rendering engine for AI agents, written in Rattle.

An agent writes a short script. Bob builds solid parts from it, checks that each one is a closed
solid, writes GLB, STL or OBJ for other tools (Blender, three.js, slicers), and can render a
physically based picture of the scene. It is one program under 1 MB with no runtime dependencies.

```
plate = box(4.0, 2.0, 0.4)
  | bevel(vertical, 0.3, segs=6)
  | cut(cyl(0.5, 0.6, segs=64))
  | cut(cyl(0.25, 0.6, segs=48), at=[(1.4,0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(-1.4,-0.5,0)])
  | mat("steel", metallic=1, roughness=0.3)
light("area", at=(-3,-4,5), look=(0,0,0), power=900, size=3)
camera((4.2,-5.0,3.4), (0,0,0), fov=34)
render(size=(1280,720), spp=64)
```

```sh
bob eval --json --out plate.glb --render plate.png plate.pipe
bob spec        # the whole language on one screen, for an agent's context
```

## What it does

- **Modeling:** boxes, cylinders, cones, spheres, tori, revolve, extrude, tubes. Union, cut and
  intersect on polygon meshes, with exact local booleans and a BSP fallback. Bevel, shell,
  solidify, subdivision surface, mirror, array and radial copies.
- **Checks:** every part is reported with watertightness, non-manifold and boundary edges, shell
  count, genus, volume, area and bounding box.
- **Materials and light:** a Principled-style BSDF (metal, roughness, glass, clearcoat, sheen,
  emission), procedural shaders (checker, noise, marble, wood, brick, voronoi and more), point,
  spot, area and sun lights, and sky.
- **Rendering:** a path tracer with a BVH, denoiser and ACES tone mapping, using every core.
- **Export:** GLB with PBR materials, lights (KHR_lights_punctual) and camera, plus STL and OBJ.

The language is compatible with Sculta-Pipe, so Sculta scripts run unchanged.

## Benchmarks

32 test parts in `bench/tasks`, run on a shared 4-core machine. Each figure is a geometric mean
over the parts. Full method and per-part tables are in [bench/results/BLENDER.md](bench/results/BLENDER.md).

| | Bob | Sculta | Blender 4.0.2 |
|---|---|---|---|
| Whole run (start, build, save), vs Bob | 1x | 1.4x slower | 130x slower |
| Modeling step only, vs Bob | 1x | 2.0x slower | 25x slower |
| Peak memory, vs Bob | 1x | 1.6x more | 59x more |
| Program size | 0.94 MB | 4.06 MB | 79 MB, plus 466 MB of libraries |
| Closed solids | 32 of 32 | 32 of 32 | 32 of 32 |

`python3 bench/compare.py` checks every part against Sculta (volume, watertightness, components,
genus) and times both. `python3 bench/blender_bench.py` adds Blender.

## For agents

[skills/bob/SKILL.md](skills/bob/SKILL.md) is a skill file that teaches an agent the language, the
checks to read and the common mistakes.

## Building with Rattle

Bob is written in [Rattle](https://github.com/anthropics/rattle), Anthropic's verified systems
language. Every source file is `.rt`.

- `src/*.rt`: the modeller, booleans, exporters and path tracer. `src/main.rt` puts them in Rattle's
  Rust dialect (`#![dialect(Rust)]`), so every overflow, bad index and division by zero is checked and
  stops the program.
- `kernel/`: plain Rattle (`.rt`) with proved contracts, for the closed-solid check and the GLB
  container. See [kernel/README.md](kernel/README.md) for what is proved so far.

```sh
ln -s /path/to/rattle third_party/rattle   # a checkout of anthropics/rattle, with build/rattle bootstrapped
bazel build //:bob                         # optimized, proofs skipped
bazel build //:bob_proved                  # proves the kernel's contracts and the whole program safe
```

Until a Rattle compiler is at hand, `cargo build --release` builds the same `src/*.rt` files with
rustc through [tools/rustc](tools/rustc/README.md), with an unproved Rust copy of the kernel. The
benchmarks so far used that build.
