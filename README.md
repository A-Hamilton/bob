# Bob

**A 3D modeling, lighting and rendering engine for AI agents.** One 1.02 MB file, no dependencies.

> **Bob is built for AI agents.** You tell your agent (Claude Code, Codex, Cursor, or any agent with
> a shell) what you want, the agent writes a short Bob script, reads the checks Bob sends back,
> fixes its own mistakes and hands you the model, picture or video. When you want to edit by hand,
> open Bob's files in Blender or any 3D tool.

If you want to support future work on Bob, you can [buy me a coffee](https://buymeacoffee.com/bndrw88).

**Download:** [latest release](https://github.com/bndrwe/bob/releases/latest) ([all releases](https://github.com/bndrwe/bob/releases)), or install with one line below.

From the agent's script, Bob builds solid parts, checks that each one is a closed
solid, exports GLB, STL or OBJ for other tools, and renders a physically based picture or animation
of the scene.

- **Small:** a single static binary of 1,019,408 bytes.
- **Fast:** up to 497x faster than Blender (220x on average) and up to 2.9x faster than Sculta (2.0x on average) on 31 benchmark parts ([numbers](#benchmarks)).
- **Photoreal:** a path tracer with HDRI and physical skies, real metals, glass, photo textures, depth of field and lens effects.
- **Made for agents:** the whole language fits on one screen (`bob spec`) so it fits in an agent's context, and every part comes back with machine-readable checks (closed solid, genus, volume, near-miss warnings) so the agent can see and fix its own mistakes.

![Bob against Sculta and Blender](bench/results/figures/summary.png)

## How to use it

You don't need to learn Bob. Your agent does.

**1. Install it.** Paste this to your coding agent (Claude Code, Codex, Cursor, or any agent with a
shell):

```
Install Bob from github.com/bndrwe/bob by running its installer: tools/install.sh on Linux or
macOS, tools/install.ps1 in PowerShell on Windows. Then run `bob spec` to learn the language.
```

Cloud agents and Linux run Bob natively. On your own Mac or Windows PC the installer runs it
through Docker or WSL.

In Claude Desktop, Cursor or any other MCP client, add Bob's MCP server, which the installer also
sets up; it prints the line to add ([details](tools/mcp/README.md)).

**2. Ask for what you want, in plain words.**

> A white ceramic coffee mug on a walnut table, soft morning light from a window. Render it at
> 1080p and give me a GLB I can open in Blender.

> A wall bracket for a 25 mm pipe with two screw holes, as an STL I can 3D print.

> A 5 second camera orbit around a brass desk lamp, as a looping GIF.

**3. Your agent builds it with Bob.** It writes a few lines of Bob script and runs it. Bob builds
every part in milliseconds and reports back on each one: is it a closed solid, how many pieces,
how many holes, its volume and size, and whether two parts almost touch without being joined.
That last one catches mistakes a person would only notice in the picture:

```
warning: parts "mug" and "handle" almost touch (gap 0.0055); join them with add() or move one
- mug: V=128 F=98 WT=ok NM=0 B=0 g=0 vol=0.167 bbox=[-0.40,-0.40,0.00]..[0.40,0.40,1.00]
- handle: V=300 F=290 WT=ok NM=0 B=0 g=0 vol=0.005 bbox=[0.41,-0.05,0.20]..[0.64,0.05,0.80]
```

The agent reads that, attaches the handle, and runs it again:

```
- mug: V=422 F=400 WT=ok NM=0 B=0 g=1 vol=0.172 bbox=[-0.40,-0.40,0.00]..[0.62,0.40,1.00]
```

One solid part with one hole through it (`g=1`, the handle loop). Then Bob renders the scene.

**4. Get your files.** Pictures as PNG, animations as GIF or video, and models as GLB, STL or OBJ
for Blender, a 3D printer, a game engine or a web page.

**5. Change it by asking.** "Make the mug blue and the handle thicker." The agent edits the script
and Bob rebuilds it in a few milliseconds. To edit by hand, open the GLB in Blender; Bob's add-on
brings in its materials, camera and lights ([details](#using-bobs-files-in-other-tools)).

<details>
<summary><b>Install it yourself</b></summary>

On Linux or macOS:

```sh
curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.ps1 | iex
```

Bob is a 64-bit Linux program (its compiler, Rattle, only targets x86-64 Linux), which is where
most agents already run: cloud agents (Claude Code on the web, Codex cloud, Devin, Copilot's
coding agent), CI and dev containers all run Bob natively. On your own Mac the installer runs it
through Docker (Docker Desktop, OrbStack or Colima), and on Windows through WSL, so the `bob`
command works the same everywhere. Both installers also save
`skills/bob/SKILL.md` as a Claude Code skill; for other agents, put it wherever the agent reads its
instructions.

To download the binary by hand, take `bob-linux-x86_64` and `SHA256SUMS` from the
[latest release](https://github.com/bndrwe/bob/releases/latest). A new release is published
automatically every time a new build lands on `main`; the same build is also kept in
[`dist/`](dist).

```sh
curl -LO https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64
curl -LO https://github.com/bndrwe/bob/releases/latest/download/SHA256SUMS
sha256sum -c SHA256SUMS && chmod +x bob-linux-x86_64
```

</details>

<details>
<summary><b>Write a script yourself</b></summary>

`plate.pipe`:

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
bob spec        # the whole language on one screen
```

More scenes are in [examples/](examples).

</details>

## What it does

- **Modeling:** boxes, cylinders, cones, spheres, tori, revolve, extrude, tubes and terrain. Union,
  cut and intersect with exact local booleans and a BSP fallback. Bevel, shell, solidify,
  subdivision surface, mirror, array and radial copies.
- **Checks:** every part reports watertightness, non-manifold and boundary edges, shell count,
  genus, volume, area and bounding box, so an agent can see its own mistakes and fix them.
- **Materials:** a Principled-style BSDF (metal, roughness, glass, clearcoat, sheen, emission) with
  energy-conserving rough metals, measured metal edge tints and brushed metal. Procedural shaders
  (wood and floor planks, marble, brick, noise, voronoi, water ripples, wear and dirt, and more)
  and photo textures mapped onto any mesh with no UVs (`tools/totex.py` converts photos).
- **Light and rendering:** point, spot, area and sun lights, HDRI and physical skies. A path tracer
  with a BVH and denoiser on every core, depth of field, bloom, lens effects and AgX or ACES tone
  mapping.
- **Animation:** the script runs once per frame with the time `t` set, so anything can move. Bob
  writes PNG frames, a looping GIF or a Y4M video.
- **Export:** GLB with PBR materials, lights and camera, plus STL and OBJ.

The language is compatible with Sculta-Pipe, so scripts for Sculta (formerly Forma) run unchanged.

## Animation

Set `render(frames=48, fps=24)`, or pass `--frames 48 --fps 24`, and Bob runs the script once per
frame with `t` (seconds), `frame`, `frames` and `fps` set. Any number can move:

```
swing = 35 * cos(radians(180 * t))
pendulum = sphere(0.2, at=(0, 0, 0.6)) | rot(swing, 0, 0, origin=(0, 0, 2.2))
a = radians(360 * frame / frames)
camera((5 * sin(a), -5 * cos(a), 2), (0, 0, 1))
```

`lerp(a, b, x)`, `ease(x)` and `clamp(x, lo, hi)` help with timing. The output format follows the
extension: `out.png` writes numbered frames, `out.gif` a looping GIF, and `out.y4m` a video that
VLC and mpv play. To make an MP4:

```sh
bob render --out clip.y4m examples/animation.pipe
ffmpeg -i clip.y4m -pix_fmt yuv420p clip.mp4
```

## Using Bob's files in other tools

- **Blender, three.js, Unity, Unreal, Godot:** use GLB. It carries meshes, PBR materials, lights
  and the camera. In Blender: File > Import > glTF.
- **3D printing and slicers:** use STL.
- **Everything else:** OBJ.

`--out` saves only the last part of a script, since earlier parts are usually build steps. Add
`--scene` to save every part:

```sh
bob eval --scene --out scene.glb scene.pipe
```

Procedural shaders (wood, marble, windows and so on) are computed inside Bob, so other tools get
their base colour, with the shader's settings stored in the material's `extras`. For Blender,
the add-on `tools/blender/bob_import.py` rebuilds those shaders as editable node materials and
sets up Bob's camera, lights, sky and ground. Install it with Edit > Preferences > Add-ons >
Install, then use File > Import > Bob scene, on a `--scene` GLB or straight on a `.pipe`
([details](tools/blender/README.md)).

## Benchmarks

32 test parts in `bench/tasks`, 5 runs each on a shared 4-core machine. Each figure is a geometric
mean over 31 parts; the chess pawn is left out because Blender's script for it uses no boolean, so
it is not the same job. Every engine starts, builds the part and saves a GLB.

| | Bob | Sculta 0.4.8 | Blender 4.0.2 |
|---|---|---|---|
| Whole run (start, build, save GLB) | 2.89 ms | 5.81 ms (2.0x slower) | 637 ms (220x slower) |
| Modeling step only | 1.07 ms | 2.51 ms (2.3x slower) | 29.0 ms (27x slower) |
| Peak memory | 1.98 MB | 5.86 MB (3.0x more) | 220 MB (111x more) |
| Cold start | 0.97 ms | 1.52 ms | 425 ms |
| Program size | 1.02 MB | 4.06 MB | 149 MB, plus 467 MB of libraries |
| Script size (o200k tokens) | 70 | 70 (same script) | 719 with the bpy helpers it needs |
| Closed solids | 32 of 32 | 32 of 32 | 32 of 32 |

Bob is faster than Sculta on all 31 parts (1.45x to 2.94x) and faster than Blender on every part's
whole run (70x to 497x). Full method and per-part tables: [bench/results/BLENDER.md](bench/results/BLENDER.md).
Charts: [bench/results/figures/benchmarks.pdf](bench/results/figures/benchmarks.pdf).

To run them: `python3 bench/compare.py` checks and times every part against Sculta,
`python3 bench/blender_bench.py` adds Blender, and `bench/tests.sh` runs the regression suite.
Prerequisites are in [bench/README.md](bench/README.md).

## Building

Bob is written in [Rattle](https://github.com/anthropics/rattle), Anthropic's verified systems
language. Every source file is `.rt`.

- `src/*.rt`: the modeller, booleans, exporters and path tracer. Only `cli.rt` does IO; every other
  module is confined. `bazel build //:bob_proved` proves every operator, index, cast and float
  operation safe. Where a bound depends on the input, `src/at.rt` and `src/conv.rt` check it at
  run time and panic, as Rust would.
- `kernel/`: Rattle with proved contracts for the closed-solid check and the GLB container. See
  [kernel/README.md](kernel/README.md).

```sh
ln -s /path/to/rattle third_party/rattle   # a checkout of anthropics/rattle, with build/rattle bootstrapped
bazel build //:bob                         # optimized, proofs skipped
bazel build //:bob_with_symbols            # with function names, for profilers
bazel build //:bob_proved                  # proves the kernel's contracts and the whole program safe
```

## License

MIT. See [LICENSE](LICENSE).
