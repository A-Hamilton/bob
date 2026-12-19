---
name: bob
description: Model 3D parts and scenes with Bob, a headless modeler and path tracer. Use to make solid parts for printing, GLB models for three.js or Blender, or rendered product shots, from a short script.
---

# Modeling with Bob

Bob reads a script (`.pipe`), builds each named part, checks it, and writes files. Run
`bob spec` once to get the whole language; this page adds what the spec leaves you to find out.
Through MCP (`tools/mcp/bob-mcp.py`) the same steps are the tools `spec`, `eval`, `render` (which
also shows you the PNG) and `inspect`.

## The loop

1. Write the script. Units are metres, Z is up, and angles are degrees.
2. Run `bob eval --json SCRIPT`. Each part prints one JSON line.
3. Read `watertight`, `boundary_edges`, `non_manifold_edges`, `components` and `volume`. A part to
   print or to cut further must be `watertight: true` with `components: 1`, unless you meant more.
   A leaky part also has `open_at`, a point on its first open edge. The `log` names the line and
   the place of an `add` that touched nothing.
4. Fix and rerun. A run takes milliseconds, so check after each change.
5. Export with `--out part.glb` (or `.stl`, `.obj`) and, for a picture, `--render shot.png`.

## Building parts

- Chain operations with `|`. A line that starts with `|` continues the one above.
- Arguments go by position or by name, and Sculta's names work too (`radius=`, `segments=`,
  `width=`): `sphere(1, 16)` is `sphere(r=1, segs=16)`. A misspelt keyword is an error that names
  the closest valid one, so read the message rather than guessing.
- `at=` takes one point or a list of points, so one `cut` can drill a whole bolt pattern.
- A cutter must pass right through: make it longer than the part is thick, or the cut leaves a skin.
- Names that start with `_` are helpers and are not exported.
- `def f(r, h=r * 2) = expr` and list comprehensions keep repeated features short; a default
  can use the parameters before it.
- `bevel(vertical, w)` rounds the vertical edges. Use `segs=1` for a chamfer, and more for a round.
  On an extruded outline it rounds the inside corners too, as Sculta does.
- `shell(t)` hollows a solid; `open_top=true` leaves the top open, as for a cup or box.
- `inst(_peg, at=[(0,0,0), (2,0,0)], rot=, scale=)` makes copies of a part, named `peg_0`, `peg_1`, ...
  (`name=` sets the stem). `rot=` and `scale=` take one value for all or one per point.
- `subsurf(n)` smooths a coarse cage. Keep cages simple; each level quadruples the faces.

## Curved and organic shapes

- `spline(pts, n)` turns a few control points into a smooth curve. Pass it to `revolve` for a vase or
  teapot body, to `extrude2d` for a guitar outline, and to `tube` or `sweep` for a bent path.
- `tube(path, [r0, r1])` tapers from start to end (a spout, a fork leg); more radii shape it on the way.
- `sweep(profile, path)` carries any closed 2D profile along a path: a rounded rectangle for a chair
  leg, a fluted star with `twist=180` for a column. Twist and scale act at path points, so give a
  dense path (a spline, or many points) for a smooth twist.
- `loft(sections)` skins cross-sections in order: a shoe upper, a saddle, a lampshade. Every section
  needs the same number of points, starting on the same side; write them with one comprehension
  (`def sec(z, w) = [(w * cos(radians(a)), w * sin(radians(a)), z) for a in range(0, 360, 10)]`).
  A section of one point closes the end in a tip. Sculta's form `loft([(z, [(x, y), ...]), ...])`
  also works: sections may differ in point count, and `t=` makes an open wall (a skirt, a lampshade).
- `sheet(rows, t=0.02)` thickens a grid of 3D points into a thin solid: cloth, a leaf, a cushion top.
  `wrap_u=true` joins each row's ends (a poncho, a drum).
- `deform("bend", axis=z, angle=55)` bends a part into an arc; `"twist"` turns it by `angle`
  along the axis, `"taper"` scales it by `1 + factor` at the far end, and
  `deform("lattice", corners=[...])` maps its box onto 8 corners in (x, y, z) bit order.
- `text3d("SN-042", size=9, depth=2.5)` makes block letters (A-Z, 0-9, space, `- . _ :`) lying on
  z = 0, centred; add them to a plate for a label, or cut them in to engrave.
- Involute gears are a few `def`s: see `examples/gear_train.pipe`. `examples/` also has an office
  chair, guitar, teapot, bicycle, table lamp, sneaker and V8 engine built this way.

## Common mistakes

- Two solids that touch only along an edge give a non-manifold edge, so `watertight: false`. Overlap
  them a little, or move them apart.
- A handle or stem placed beside a body, not into it, stays a separate component. When two shown
  parts come within 2% of the smaller one's size without touching, `eval` prints
  `warning: parts "a" and "b" almost touch (gap ...)` on stderr.
- Coplanar faces in a `cut` are handled, but cutters that end exactly on a face are slower. Push
  them a little past it.
- An `extrude2d` outline or `revolve` profile that crosses itself is an error, since the surface
  would pass through itself. A `revolve` profile that ends where it starts makes a ring.
- Every part needs a name: a part built on a line of its own would be thrown away, so it is an
  error, as is setting a part to an undefined name or giving an axis other than x, y or z.
- `scale` with one number scales all three axes; give three to scale one.

## Scenes and rendering

- `mat(...)` sets the material of the part it follows. Presets such as `steel`, `glass` and `walnut`
  work by name. `subsurface=1, sss_radius=0.002` lets light soak into porcelain, marble, wax or
  skin (radius in metres, or `(r,g,b)` for warm skin); the `ceramic` and `marble` presets use it.
- Light with one large `area` light as key and one or two dimmer ones as fill. `power` is in watts.
- `camera(at, look, fov=)` frames the shot. Without one, `render(view=iso)` picks a view.
- `render(spp=64)` is a good preview; 256 and up for a final picture. The denoiser is on by default.
- Landscapes: `terrain(sx, sy, height, res=250, ridged=true, falloff=0.15)` with `mat("alpine",
  snow=z)`, lit by `world(physical=1, sun=(x,y,z))`; a low sun z gives a sunset. Add `fog=0.01,
  fog_height=5` so distant ranges turn hazy blue. `flat=(x,y,r)` carves a lake basin.
- Night cities: `box(...) | mat("windows", lit=0.5)` lights offices floor by floor and fades to a
  smooth glow far away. For blue hour use a deep blue `world(top=, horizon=)` with
  `glow=(0.09, 0.05, 0.03)` for city light over the skyline. Water that streaks lights like a real
  river: `mat(color=(0.004, 0.008, 0.015), roughness=0.03, shader="ripple", scale=0.3, bump=8)`.
  Bloom turns on by itself in a dark world (`render(bloom=0)` turns it off); `tonemap="agx"` keeps
  bright lights from clipping.
- Photo textures look far more real than procedural ones: `mat(texture="oak.hdr",
  rough_tex="oak_rough.hdr", bump_tex="oak_bump.hdr", bump=1, tscale=2)` boxes the maps onto any
  mesh in world space, tiles `tscale` metres wide. Convert photos with `tools/totex.py in.jpg
  out.hdr` (`--linear` for roughness and bump maps); `examples/textures/fetch.sh` gets CC0 wood
  and brick.
- Animation: `render(frames=48, fps=24)` reruns the script for every frame with `t` (seconds),
  `frame`, `frames` and `fps` set, so write motion as plain expressions: `| rot(0, 0, 90 * t)`,
  `camera((4 * cos(t), 4 * sin(t), 2), (0, 0, 0))`, `power=lerp(20, 80, ease(t))`. The extension
  picks the output: `--render clip.gif` (plays anywhere), `clip.y4m` (raw video; `ffmpeg -i
  clip.y4m clip.mp4`) or `f.png` (frames `f_0000.png`...). Preview with `--size 320x180 --spp 8`
  and a few `--frames` before the full clip; every frame costs a full render.
- `--out x.glb` writes the last part built; add `--scene` to write every part. A GLB also carries
  the script's lights and camera, which three.js and Blender read.
- When the user wants the whole scene in another tool, always export with `--scene`. For Blender,
  point them to `tools/blender/bob_import.py`, which rebuilds Bob's shaders as node materials.

## Using the GLB in three.js

```js
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
new GLTFLoader().load('part.glb', (gltf) => scene.add(gltf.scene));
```

Bob writes Y-up glTF as the format requires, with metallic-roughness PBR materials, so
`MeshStandardMaterial` lighting in three.js matches Bob's own renders closely. Set
`renderer.physicallyCorrectLights` (or use three.js r155 and later) for its light units.
