# bob

A 3D modeling, lighting and rendering engine for AI agents, written in Rattle.

If you want to support future work on Bob, you can [buy me a coffee](https://buymeacoffee.com/bndrw88).

An agent writes a short script. Bob builds solid parts from it, checks that each one is a closed
solid, writes GLB, STL or OBJ for other tools (Blender, three.js, slicers), and can render a
physically based picture of the scene. It is one program of 1.03 MB (1,029,632 bytes) with no runtime dependencies.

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

## Download

Get the latest `bob-linux-x86_64` from [Releases](https://github.com/bndrwe/bob/releases). It is a
single static file for 64-bit Linux with nothing to install:

```sh
curl -LO https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64
chmod +x bob-linux-x86_64 && ./bob-linux-x86_64 version
```

To build it yourself, see [Building with Rattle](#building-with-rattle).

## What it does

- **Modeling:** boxes, cylinders, cones, spheres, tori, revolve, extrude, tubes. Union, cut and
  intersect on polygon meshes, with exact local booleans and a BSP fallback. Bevel, shell,
  solidify, subdivision surface, mirror, array and radial copies.
- **Checks:** every part is reported with watertightness, non-manifold and boundary edges, shell
  count, genus, volume, area and bounding box.
- **Materials and light:** a Principled-style BSDF (metal, roughness, glass, clearcoat, sheen,
  emission), procedural shaders (checker, noise, marble, wood, brick, voronoi and more), photo
  textures (colour, roughness and bump maps boxed onto any mesh, no UVs; `tools/totex.py` converts
  photos), point, spot, area and sun lights, and sky.
- **Rendering:** a path tracer with a BVH and denoiser, using every core: HDRI and physical sky
  lighting, depth of field, bloom, lens effects (vignetting, chromatic aberration, grain), and AgX
  or ACES tone mapping.
- **Export:** GLB with PBR materials, lights (KHR_lights_punctual) and camera, plus STL and OBJ.
- **Animation:** the script runs once a frame with the time `t` set, so anything can move; Bob
  writes numbered PNG frames, a looping GIF or a Y4M video.

The language is compatible with Sculta-Pipe, so scripts for Sculta (formerly Forma) run unchanged.

## Animation

`render(frames=48, fps=24)` (or `--frames 48 --fps 24` on the command line, which wins) makes Bob
run the script once for each frame with `t` (seconds), `frame` (from 0), `frames` and `fps` set.
Without them `t` is 0 and every script renders one still, as before. Any number can move:

```
swing = 35 * cos(radians(180 * t))
pendulum = sphere(0.2, at=(0, 0, 0.6)) | rot(swing, 0, 0, origin=(0, 0, 2.2))
a = radians(360 * frame / frames)
camera((5 * sin(a), -5 * cos(a), 2), (0, 0, 1))
light("point", at=(2, 2, 3), power=lerp(20, 80, ease(t / 2)))
```

`lerp(a, b, x)`, `ease(x)` (smoothstep on 0..1) and `clamp(x, lo, hi)` help with the timing. The
output picks the format by extension: `out.png` writes `out_0000.png`, `out_0001.png` and so on,
`out.gif` a looping GIF (6x7x6 colour cube with ordered dither), and `out.y4m` an uncompressed
YUV4MPEG2 video that VLC and mpv play. Frames stream to the file as they render. For an MP4:

```sh
bob render --out clip.y4m examples/animation.pipe
ffmpeg -i clip.y4m -pix_fmt yuv420p clip.mp4           # or, from PNG frames:
ffmpeg -framerate 30 -i out_%04d.png -pix_fmt yuv420p out.mp4
```

`--out` with GLB, STL or OBJ exports frame 0.

## Benchmarks

32 test parts in `bench/tasks`, run on a shared 4-core machine, 5 runs each. Each figure is a
geometric mean over 31 parts: the chess pawn is left out because Blender's script for it uses no
boolean, so it is not the same job. Charts: [bench/results/figures/benchmarks.pdf](bench/results/figures/benchmarks.pdf).
Full method and per-part tables: [bench/results/BLENDER.md](bench/results/BLENDER.md).

| | Bob | Sculta 0.4.8 (formerly Forma) | Blender 4.0.2 |
|---|---|---|---|
| Whole run (start, build, save GLB) | 2.89 ms | 5.81 ms (2.0x slower) | 637 ms (220x slower) |
| Modeling step only | 1.07 ms | 2.51 ms (2.3x slower) | 29.0 ms (27x slower) |
| Peak memory | 1.98 MB | 5.86 MB (3.0x more) | 220 MB (111x more) |
| Cold start | 0.97 ms | 1.52 ms | 425 ms |
| Program size | 1.03 MB | 4.06 MB | 149 MB, plus 467 MB of libraries |
| Script size (o200k tokens) | 70 | 70 (same script) | 719 with the bpy helpers it needs |
| Closed solids | 32 of 32 | 32 of 32 | 32 of 32 |

Bob is faster than Sculta on all 31 parts (1.45x to 2.94x) and faster than Blender on every part's
whole run. Page 3 of the PDF times three parts step by step on all three tools; the scripts and
harness are in [bench/steps](bench/steps).

`python3 bench/compare.py` checks every part against Sculta (volume, watertightness, components,
genus) and times both. `python3 bench/blender_bench.py` adds Blender, and `python3 bench/figures.py`
redraws the PDF. `bench/tests.sh` runs the regression suite (tasks, handmade cases, fuzz seeds).

### Bench prerequisites

- Python packages for the figure scripts: `pip install -r bench/requirements.txt` (matplotlib; numpy/Pillow only for `docs/render_compare/run_compare.py`'s side-by-side images).
- A Sculta binary: point `SCULTA` at it (`compare.py` defaults to `sculta` on your PATH; `tests.sh` and `fuzz.py` default to a path under `/home/user`, so set the env var elsewhere).
- Blender benchmarks: Blender 4.0.2 and GNU time (`apt install blender time`). `fuzz.py` and `blender_bench.py` are Linux-only (resource limits, `wait4`, `ldd`).
- HDR examples (`examples/hdri_lighting.pipe`, `examples/wear_and_dirt.pipe`, `bench/photoreal/*.pipe`) need the environment maps from `bench/photoreal/fetch_hdr.sh`, which downloads them into the gitignored `bench/photoreal/hdr/`.

## For agents

### Install it in your agent

Paste this to your coding agent (Claude Code, Codex, Cursor, or any agent with a shell):

```
Install Bob from github.com/bndrwe/bob: download bob-linux-x86_64 from the latest release into
~/.local/bin/bob and make it executable, then save skills/bob/SKILL.md from the repo as a skill
(for Claude Code: ~/.claude/skills/bob/SKILL.md). Run `bob spec` to learn the language.
```

Or run it yourself:

```sh
mkdir -p ~/.local/bin ~/.claude/skills/bob
curl -L -o ~/.local/bin/bob https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64
chmod +x ~/.local/bin/bob
curl -L -o ~/.claude/skills/bob/SKILL.md https://raw.githubusercontent.com/bndrwe/bob/main/skills/bob/SKILL.md
bob version
```

For agents other than Claude Code, put SKILL.md wherever that agent reads instructions (or paste
it into its context). The binary is for 64-bit Linux; on macOS or Windows, run it in Linux, WSL or
a container, or [build it](#building-with-rattle).

[skills/bob/SKILL.md](skills/bob/SKILL.md) teaches an agent the language, the checks to read and
the common mistakes. `bob spec` prints the whole language on one screen.

## Building with Rattle

Bob is written in [Rattle](https://github.com/anthropics/rattle), Anthropic's verified systems
language. Every source file is `.rt`.

- `src/*.rt`: the modeller, booleans, exporters and path tracer, in plain Rattle. Only `cli.rt` does
  IO; every other module is confined. `bazel build //:bob_proved` proves every operator, index,
  cast and float operation in them safe. Where a bound depends on the input (a face's vertex index,
  a count of faces), `src/at.rt` and `src/conv.rt` check it at run time and panic, as Rust would.
- `kernel/`: plain Rattle (`.rt`) with proved contracts, for the closed-solid check and the GLB
  container. See [kernel/README.md](kernel/README.md) for what is proved so far.

```sh
ln -s /path/to/rattle third_party/rattle   # a checkout of anthropics/rattle, with build/rattle bootstrapped
bazel build //:bob                         # optimized, proofs skipped
bazel build //:bob_with_symbols            # the same program with its function names, for profilers
bazel build //:bob_proved                  # proves the kernel's contracts and the whole program safe
```

## License

MIT. See [LICENSE](LICENSE).
