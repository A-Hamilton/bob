# Exporting FBX with Bob

The optional build writes FBX 7.4 binary files directly. The exporter is part of the Bob executable, works offline and needs no converter, Autodesk SDK or Blender installation. Run `bob spec fbx` for a short reference.

## Build the exporter

Run one command from the checkout. The builder needs Git and Python 3.10+ and the toolchain for the selected target. It applies [the integration patch](../tools/fbx/export.patch) in a temporary directory, adds the FBX modules and repacks the help there. No build step changes `src/`, the standard build or `dist/`.

| Platform | Command | Output |
| --- | --- | --- |
| Windows x64, MSVC Rust and Visual Studio Build Tools | `python tools/fbx/build.py windows-msvc` | `target/bob-fbx-windows-msvc.exe` |
| Windows x64, GNU target | `python3 tools/fbx/build.py windows` | `target/bob-fbx-windows-x86_64.exe` |
| Linux x64, Rust | `python3 tools/fbx/build.py linux` | `target/bob-fbx-linux-rust` |
| Linux x64, Rattle | `python3 tools/fbx/build.py bob` | `target/bob-fbx` |
| macOS, Apple silicon | `python3 tools/fbx/build.py macos` | `target/bob-fbx-macos-arm64` |
| macOS, Intel | `python3 tools/fbx/build.py macos-intel` | `target/bob-fbx-macos-x86_64` |

See the [native builder](../tools/native/README.md) for Rust prerequisites. For Rattle set up [the standard checkout](../README.md#building) with `third_party/rattle` first. Use `python3 tools/fbx/build.py bob_proved` to run the prover on the optional sources. Normal builds keep their original commands and do not compile FBX.

## Try it

Use the executable above in place of `bob` in these examples. For instance, on Windows use `./target/bob-fbx-windows-msvc.exe spec fbx`.

```sh
bob eval --shape blink=1 --out pip.fbx examples/game_character.pipe
bob eval --scene --out lamp.fbx examples/table_lamp.pipe
```

In Blender, choose **File → Import → FBX** and leave scale at 1. The first example contains ten meshes on a shared skeleton. In the Action Editor select `idle`, `walk`, `run`, `jump`, `turn` or `attack`. Select `eyes` and move the `blink` shape key from 0 to 1. The second example includes the lamp's scene. In Godot 4.3 or later with the ufbx importer, copy the file into a project and inspect the imported scene and AnimationPlayer.

In Three.js, keep the full group returned by `FBXLoader`. The loader applies a rotation at the root to convert Z up to Y up. Version r188 reports area lights as unsupported and uses point lights for them.

### Checking Pip in Maya and Unreal Engine

- **Maya 2027**. Import one take at a time into a clean scene at 30 fps. The FBX take list has six entries. The ten skinned meshes share 58 joints. Change the `blink` weight on the eyes from 0 to 1 to close them.
- **Unreal Engine 5.9**. Import as a skeletal mesh with animations and morph targets enabled. Interchange creates a skeleton, one skeletal mesh and six animation sequences. Look for `blink` on the mesh. The expected clip lengths in seconds are 4, 1.1, 0.7, 1.3, 1 and 1, in the order above.

## Choosing what to export

| Goal | Command |
| --- | --- |
| Last part, or all visible bound parts when a skeleton is present | `bob eval --out model.fbx model.pipe` |
| All exported parts and their hierarchy | `bob eval --scene --out scene.fbx scene.pipe` |
| FBX and GLB from one script | `bob eval --scene --out scene.fbx --out scene.glb scene.pipe` |
| Write to a temporary path | `bob eval --format fbx --out model.tmp model.pipe` |
| Multiple scripts, with an existing output directory | `bob eval --scene --out-dir out --ext fbx a.pipe b.pipe` |
| One file per parameter choice | `bob eval --out-dir out --ext fbx --variant "w=1" --variant "w=2" model.pipe` |
| Transport via stdin, with a machine-readable report | `bob eval --json --out model.fbx -` |

The suffix is case insensitive. Explicit `--format` applies to all `--out` paths. Batch processing uses `--ext`. The [MCP server](../tools/mcp/README.md) accepts `.fbx` in `out`, `fbx` in `ext`, and a `shapes` object such as `{"blink":1}`. Set `BOB` to the full path of the FBX executable and `BOB_FBX=1` in the server environment.

## Morph targets and animation

A shape parameter is a top-level assignment in a regular Bob script. For example, save this as `face.pipe`.

```text
blink = 0
wide = 0
_eye = sphere(0.1, segs=24, rings=12)
  | scale(0.7+0.2*wide,0.5,1.3-1.2*blink)
  | move(0.16,0,0)
eyes = _eye | mirror(x) | mat("gloss",color="#355070")
```

```sh
bob eval --shape blink=1 --shape wide=1 --out face.fbx face.pipe
```

Each setting is applied independently on top of the base `--set` values at the first frame. The parameter name becomes the channel name. A value of 100% in an FBX reader reproduces that target. Unchanged parts do not get empty channels. A missing part, a change to the polygon connectivity, a repeated parameter, or a variant that moves no selected vertices produces an error before writing that FBX.

Use `render(frames=24, fps=24)` or the CLI options `--frames` and `--fps` to sample a single take. `clips()` creates a separate animation stack for each named clip. Each starts at time zero. Bob samples the endpoint too, so 24 intervals at 24 fps cover one second. Rigid transforms use translation, unwrapped XYZ rotations and scale. The camera transform is sampled as well.

When a channel moves in any clip, the other clips include keys for its value even when it stays still. For example, switching from a turn to a walk resets the character's heading. Manual `--shape` controls remain unkeyed.

`bind()` exports the neutral mesh, bind pose, joint hierarchy and skin clusters. Bones ending in `_half` are part of Bob's skinning algorithm. Several meshes with the same skeleton and motion share one rig. Shape deltas operate in bind space. In a deformation with fixed vertex order and faces, changed samples become animated blend shapes. Repeated samples share their target. A change to topology or part presence can leave an unskinned part static with a warning. A skin retains the initial topology and weights. Keep these stable across frames and across explicit targets.

## Interchange details

- The file uses a right-handed coordinate system with Z up and stores lengths in centimetres. `units("mm")` converts a 10 mm edge to 1 cm. The default script unit is a metre.
- Geometry is triangulated with Bob's shaded corner normals. An OBJ's UV seams survive. Other faces get a dominant-axis box projection. Smooth blending between projections is specific to the Bob renderer.
- `group()` and `pivot()` set the hierarchy and local origins of unskinned meshes. Eligible static `inst()` copies in a scene share geometry and material. A separate mesh is needed for varying shapes, some nonuniform stretches or world-projected maps.
- Each part has one material. The writer emits Phong properties and extra surface parameters. Colour, roughness, bump, clearcoat and normal maps are embedded as PNGs, with generated filenames. HDR inputs become 8-bit maps. The reader determines which material channels it uses.
- Cameras and lights are included when the script defines them. The file samples camera and light transforms, perspective lens and focus, light intensity and colour. Keep lights in the same order across frames. Animated focus uses Blender's convention of thousandths of a scene unit. Check focus in other readers. Some readers may ignore light curves or show area lights as points. Materials use the first frame.
- Procedural patterns export a representative colour. Fur strands, weather, the environment, render-only ground and post-processing remain specific to the renderer. FBX import into Bob is outside this exporter. `load()` and `inspect` accept OBJ and STL.
- Output is assembled in memory. FBX 7.4 has 32-bit file offsets, so files must be smaller than 4 GiB. Shape storage is limited to 16 million changed vertex offsets. Reduce mesh detail or frame count for long deformations.

## Verification

Use the path for your build from the table above. The following example checks a Linux Rattle build.

```sh
export BOB="$PWD/target/bob-fbx"
python3 tools/text/pack.py --check
python3 bench/test_fbx.py -v
BOB_FBX=1 python3 tools/mcp/test_mcp.py
blender -b --factory-startup --python-exit-code 1 -P bench/fbx_blender.py
GODOT=godot python3 bench/fbx_godot.py
```

The full Blender script targets Blender 4.3's Python FBX importer. On Blender 5.2 the legacy importer can raise an error on `CyclesLightSettings.cast_shadow` when reading a light. Use the native importer for Pip. In a separate material test that importer read roughness but left metallic at zero.

The Python tests parse the binary records directly. The optional Blender test imports the generated files, checks geometry, materials, instances and clips, and compares evaluated vertex positions against static OBJ snapshots. The optional Godot test creates a temporary project and checks the imported instances, bones, clips and shape names. Neither application is required to export a model.
