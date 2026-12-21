---
name: bob
description: Model 3D parts and scenes with Bob, a headless modeler and path tracer. Use to make solid parts for printing, GLB models for three.js or Blender, or rendered product shots, from a short script.
---

# Modeling with Bob

Run `bob spec` first: the grammar, shapes, operations, materials, lights, pitfalls and an example.
Read `bob spec materials`, `scene`, `anim`, `rig` (skeletons, poses, characters that move),
`sculta` (gears, threads, text, lofts, deforms, copies) or `cli` only when you need them. Through
MCP the same steps are the tools `spec`, `eval`, `render` (it shows you the PNG) and `inspect`.

## The loop

1. Write the script (`.pipe`).
2. `bob eval --json s.pipe` (milliseconds). Each part reports `watertight`, `volume` and its box,
   plus `components` when it is not in one piece and `genus` when it has holes through it (a mug
   with a handle has 1). `warnings` name likely mistakes, such as a cut that misses or parts that
   almost touch. A part has one material: keep differently coloured pieces as separate parts.
3. Fix until every part is watertight, in as many pieces as you meant, with no warnings. Check
   sizes, layout and contact from the boxes (a cup stands on a table when its `bbox_min` z equals
   the table's `bbox_max` z): no render needed for that.
4. Look once: `bob eval --preview --render s.png s.pipe` (400 px, 8 samples, under a second).
5. Final: `bob eval --render s.png --out s.glb s.pipe`. `--out` writes the last part (all
   the parts bound to a skeleton, if there are any); add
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

Colours are sRGB, as in CSS: `color=(0.8, 0.1, 0.1)` or `color="#cc1a1a"`.
Light `power` is in watts and falls off with distance: about 10 W for an area light half a metre
from a small part, 300 W at 2 to 3 metres for a table, and a `world(sun=...)` for outdoors.
With `light(at=[p1, p2, ...])` each light gets the full `power`, so divide it by the count.

## Tips

- `revolve` anything round (vases, pawns, bottles); `spline(pts, n)` smooths a few control points
  first. `tube(path, [r0, r1])` tapers along a path (a spout, a leg).
- `subsurf(n)` smooths a coarse cage: each level turns every face into one quad per corner.
- `at=` takes a list of points, so one `cut` drills a whole bolt pattern. `def` and comprehensions
  keep repeated parts short.
- A `thread` starts at z=0, not centred: `align_z0(z)` it onto a bolt head, overlapping a little,
  then `add`. Two gears of one module mesh at `module * (z1 + z2) / 2`, the second turned
  `180 / z2` degrees when `z2` is even.
- Water is a box with `mat("water", shader="ripple", scale=3, bump=8)`, its bottom sunk a little
  into the basin or floor (faces that coincide render badly); `color=` is the tint after 1 m.
- `examples/` has a gear train, office chair, guitar, teapot, bicycle, lamp, sneaker and V8 engine.

## Trees, characters, water and game assets

Read `scenes.md`, in this folder, before you build trees, characters, water, node groups for a game
engine, motion or a realistic outdoor render.

## Other tools

Bob writes Y-up glTF with metallic-roughness materials, so three.js
(`new GLTFLoader().load('s.glb', g => scene.add(g.scene))`) and Blender read it directly. For
Blender, `tools/blender/bob_import.py` imports a `--scene` GLB or a `.pipe` with Bob's shaders
rebuilt as node materials.
