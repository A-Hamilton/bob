---
name: bob
description: Model 3D parts and scenes with Bob, a headless modeler and path tracer. Use to make solid parts for printing, GLB models for three.js or Blender, or rendered product shots, from a short script.
---

# Modeling with Bob

Run `bob spec` first: the grammar, the shapes and operations with their arguments, materials,
lights, the pitfalls and an example scene that runs as is. Read `bob spec materials`, `scene`,
`anim`, `rig` (skeletons, poses, characters that move), `sculta` (gears, threads, text, lofts, deforms, copies) or `cli` only when you need them.
Through MCP the same steps are the tools `spec`, `eval`, `render` (it shows you the PNG) and
`inspect`.

## The loop

1. Write the script (`.pipe`). Metres, Z up, degrees. Shapes are centred on the origin: use `z0=`.
2. `bob eval --json s.pipe` (milliseconds). Each part reports `watertight`, `volume`, `bbox_min`
   and `bbox_max`, plus `components` when it is not in one piece and `genus` when it has holes
   through it (a mug with a handle has 1). A `warnings` list names likely mistakes: a cut that
   misses, an add that leaves pieces apart, an add that drops the tool's material (a part has
   one: keep differently coloured pieces as separate parts), parts that almost touch, an empty
   part, a piece held twice, walls or an offset with no room, a material name that is no preset.
3. Fix until every part is watertight, in as many pieces as you meant, with no warnings. Check
   sizes, layout and contact from the boxes (a cup stands on a table when its `bbox_min` z equals
   the table's `bbox_max` z): no render needed for that.
4. Look once: `bob eval --preview --render s.png s.pipe` (400 px, 8 samples, under a second).
5. Final: `bob eval --render s.png --out s.glb s.pipe`. `--out` writes the last part (all
   the parts bound to a skeleton, if there are any), and a warning names the others; add
   `--scene` to write every part, with the lights and camera.

An error gives the line and column and what is wrong: fix exactly that and rerun.

## Many models at once

Batch when you build several models, or sizes and colours of one, instead of one call each.
Keep the knobs as top-level variables (`w = 1.2`), then:

- `bob eval --out-dir out a.pipe b.pipe c.pipe` writes `out/a.glb`, `out/b.glb`, ... (the folder
  must exist; `--ext stl` for other formats) and prints one JSON line per script, `script` first.
  A failing script does not stop the rest.
- `--set w=2` replaces the value of `w = ...` in the script, for any run. For a sweep in one call:
  `bob eval --out-dir out --variant w=0.8 --variant 'w=1.6;top="steel"' table.pipe` writes
  `out/table_0.glb`, `out/table_1.glb`.
- Through MCP: `eval` with `sets: [{"w": 0.8}, {"w": 1.6, "top": "steel"}]` and `out_dir`, or
  `scripts: {"name": script, ...}`. One call returns a compact line per model.

## Two more examples

```
vase = revolve(spline([(0,0), (0.05,0), (0.09,0.06), (0.06,0.18), (0.035,0.24), (0.045,0.28)], 8), segs=64)
  | shell(0.003) | smooth() | mat("ceramic", color=(0.485,0.626,0.798))
render(size=(800,800), spp=64)
```

```
house = box(6, 4, 3, z0=0) | add(extrude2d([(-3.2,0), (3.2,0), (0,2)], 0, 4.4) | rot(90,0,0) | move(0,2.2,3))
  | cut(box(1, 1, 2, at=(0,-2,1)))
  | mat(color=(0.931,0.906,0.854), roughness=0.9)
lawn = box(40, 40, 0.1, z0=-0.1) | mat(color=(0.537,0.701,0.424), roughness=1)
world(physical=2, sun=(-0.5,-1,0.35))
camera((12,-14,4), (0,0,2), fov=40)
render(size=(1280,720), spp=64)
```

Colours are sRGB, as in CSS or a colour picker: `color=(0.8, 0.1, 0.1)` (0 to 1) or `color="#cc1a1a"`.
Light `power` is in watts and falls off with distance: about 10 W for an area light half a metre
from a small part, 300 W at 2 to 3 metres for a table, and a `world(sun=...)` for outdoors.
With `light(at=[p1, p2, ...])` each light gets the full `power`, so divide it by the count.

## Tips

- `revolve` a list of `(r, z)` points for anything round (vases, pawns, bottles); `spline(pts, n)`
  smooths a few control points first.
- `tube(path, [r0, r1])` tapers along a 3D path (a spout, a leg); `sweep(profile, path)` carries a
  2D outline along one.
- `bevel(vertical, w)` rounds vertical edges (`segs=1` chamfers); `shell(t)` hollows, open at the
  top by default; `subsurf(n)` smooths a coarse cage (each level turns every face into one quad
  per corner, 4 per face on a quad mesh).
- `at=` takes a list of points, so one `cut` drills a whole bolt pattern. `def f(r, h=r * 2) = expr`
  and comprehensions keep repeated parts short.
- A `thread` starts at z=0, not centred: `align_z0(z)` it onto a bolt head, overlapping a little,
  then `add`. Two gears of one module mesh at `module * (z1 + z2) / 2`, the second turned
  `180 / z2` degrees when `z2` is even.
- Water is a box with `mat("water", shader="ripple", scale=3, bump=8)`, its bottom sunk a little
  into the basin or floor (faces that coincide render badly); `color=` is the tint after 1 m.
- `examples/` has a gear train, office chair, guitar, teapot, bicycle, lamp, sneaker and V8 engine.

## Trees, characters, water and game assets

- Game-ready GLB: one part per material or moving piece, named as the engine should see it. Model
  a repeated piece once at the origin, bottom on z=0, and place it with `inst` (copies `name_0`,
  `name_1`, ...). `group("level/walls", ["wall", "door"])` builds the node tree (a name takes its
  inst copies); `pivot=(x,y,z)` puts the group's origin on a hinge or joint. Low poly: `segs=6..10`,
  `icosphere(r, 1)`, `flat()`. Colours are sRGB, as in CSS or hex.
- Trees: limbs are `tube(path, [r0, r1], segs=8)` on `resample(spline([a, mid, b], 4), 6)`. A
  recursive `def limbs(p, ..., d) = [tube(...)] + [m for c in kids(...) for m in limbs(..., d - 1)]
  if d > 0 else []` grows them; `join(limbs(...))` keeps them as one part without booleans (fast,
  overlaps fine). A twin `def tips(...)` gives the branch ends for `inst(_leaf, at=...)`; vary
  angles and sizes with `rand(i, seed=)`. Stylised: stacked `cone`s (pine), `icosphere` blobs.
- Characters: `def` joint points with a side `s` (1 or -1), limbs `tube([a, b], [r0, r1])` plus a
  sphere at the joint, torso `revolve` scaled flat, head an `icosphere`. About 7.5 heads tall,
  hips at half height. Nest groups on the joints: hero > spine > shoulder_l > elbow_l.
- Water: `sheet(rows=[[(x, y, wave(x, y)) for x in xs] for y in ys], t=0.02) | smooth() |
  mat("water")`, `wave` a sum of 2 or 3 sines in different directions; rings with `wrap_u=true`
  make a round pond. Put a dark bed below and let the bank overlap the edge.
- No slices or dicts: `[xs[i] for i in range(0, len(xs), 2)]`, lists join with `+`.
  See `examples/tree.pipe`, `character.pipe`, `pond.pipe` and `game_kit.pipe`.
- Realistic renders: texture every large surface (`def bark(m) = mat(m, texture=, rough_tex=,
  bump_tex=, tscale=)`; generate the maps in examples/textures first: bark, plaster, flagstone,
  rock, pebbles with `python3 examples/textures/make_textures.py`, grass, wood and brick with
  `bash examples/textures/fetch.sh`), give
  smooth height maps a big `bump=` (10 to 30), split leaves and grass into 2 or 3 parts in
  slightly different colours, light with `world(physical=)` and a low sun, and keep the camera low.
  Water: sink `mat("water", depth=, shader="ripple")` a little into its bed. A cut box must clear
  the solid on every side, or a thin lid is left over.
- Motion (`render(frames=)` reruns the script with `t`): waves as travelling sines with
  `omega = sqrt(9.81 * k)`; wind as sway that grows and lags toward the twigs, a phase offset
  per limb from `rand(id)`, plus fast leaf flutter. See the `*_real.pipe` examples.

## Other tools

Bob writes Y-up glTF with metallic-roughness materials, so three.js
(`new GLTFLoader().load('s.glb', g => scene.add(g.scene))`) and Blender read it directly. For
Blender, `tools/blender/bob_import.py` imports a `--scene` GLB or a `.pipe` with Bob's shaders
rebuilt as node materials.
