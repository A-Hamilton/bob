---
name: bob
description: Model 3D parts and scenes with Bob, a headless modeler and path tracer. Use to make solid parts for printing, GLB models for three.js or Blender, or rendered product shots, from a short script.
---

# Modeling with Bob

Run `bob spec` first: the language, the commands and an example. More only when you need it: `bob spec gear`
explains one name or word, `bob spec rig` a topic (figures that move). (MCP has the tools `spec`, `eval`, `render`, which
shows you the PNG, and `inspect`.) What the spec does not say:

1. A part has one material: keep differently coloured pieces as separate parts.
2. `bob eval s.pipe` takes milliseconds. Fix until there are no warnings (they name likely mistakes: a
   cut that misses, parts that almost touch, a piece held twice) and every part is `WT=ok` (`NO` leaks near
   `open_at`), in as many `pieces` and with as many holes `g` as you meant (a mug with a handle has 1).
   An error gives line and column: fix exactly that. Sizes and contact are in the boxes, no render
   needed: a cup stands on a table when their z values meet.
3. Look once, with `--preview` (400 px, 8 samples), then make the final files; a warning names the parts that
   `--out` left out. If the user wants it fast or quick, or a draft of a video, add `--fast` (drawn, no ray
   tracing) and tell them so. Final or photoreal: leave it out.
4. Several models, or sizes of one, in one call: `bob eval --out-dir out a.pipe b.pipe`, or
   `--variant w=0.8 --variant 'w=1.6;top="steel"'` for the script's top-level `w = ...`
   (MCP: `scripts`, `sets`, `out_dir`). More: `bob spec Batch`.

- Colours are sRGB, as in CSS: `mat(color="#89b36c")`. Light `power` is in watts and falls off with
  distance: about 10 W for an area light 0.5 m from a small part, 300 W at 2 to 3 m for a table; each of
  `light(at=[p1, p2])` has all of it. Outdoors: `world(physical=2, sun=(-0.5,-1,0.35))`.
- `revolve` anything round; a vase: `revolve(spline([(0,0), (0.09,0.06), (0.035,0.24), (0.045,0.28)], 8),
  segs=64) | shell(0.003) | smooth()`. `tube(path, [r0, r1])` tapers (a spout, a leg). `subsurf(n)`
  smooths a coarse cage. One `cut` with a list as `at=` drills a whole bolt pattern.
- Trees, characters, water, node groups for a game engine, motion or realistic outdoor renders:
  first read `scenes.md`, in this folder.
- three.js and Blender read the GLB directly (Y-up). `tools/blender/bob_import.py` imports a
  `--scene` GLB or a `.pipe` with Bob's shaders rebuilt as node materials.
