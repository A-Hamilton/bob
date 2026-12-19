# Bob scene importer for Blender

`bob_import.py` opens a Bob scene in Blender with node materials that rebuild Bob's procedural
shaders, so wood, marble, brick, windows, metals and glass look the same as in Bob's own render
and stay editable. Tested with Blender 4.0.

## Install

Edit > Preferences > Add-ons > Install..., pick `tools/blender/bob_import.py`, then tick
"Import-Export: Bob scene importer". To open `.pipe` scripts directly, set "Bob binary" in the
add-on's preferences to your `bob` executable.

## Use

File > Import > Bob scene (.glb/.pipe), then pick either:

- a GLB written with `bob eval --scene --out scene.glb scene.pipe` (without `--scene` the GLB
  holds only the last part), or
- a `.pipe` script: the add-on runs `bob eval --scene --out` on it for you.

From a shell, without the UI:

```sh
blender --python tools/blender/bob_import.py -- scene.glb
blender --python tools/blender/bob_import.py -- scene.pipe --bob ~/.local/bin/bob
```

Add `-b` to run headless, and `--no-materials`, `--no-camera`, `--no-lights`, `--no-world` or
`--no-ground` to turn an option off.

## Options

- **Rebuild Bob materials** (on): rebuilds every material that has Bob's `extras` as a Principled
  BSDF tree (noise, Voronoi and white noise textures, math nodes, bump). Patterns are in the part's
  own space, centred on its bounding box, as in Bob, so they need no UVs and move with the object.
  The two colours sit in a node labelled "Bob colors"; the scale is in the "q = p * scale" node.
- **Use Bob camera** (on): makes Bob's camera the scene camera with the same vertical field of view
  and image size.
- **Import lights** (on): point, spot and sun lights keep Bob's power (Blender watts and Bob's use
  the same convention; the sun is in W/m2). Bob's area lights come back as square area lights.
- **Bob world** and **Bob ground** (on, need the `.pipe`): sets up Bob's gradient sky, HDRI or
  physical sky, and adds the ground plane Bob draws under the scene (500 m square).
- With the `.pipe` known, the add-on also copies Bob's render settings: image size, tonemap and
  exposure, bounces, the indirect clamp, and depth of field from `camera(aperture=, focus=)`.
- **Read a .pipe next to the .glb** (on): `scene.pipe` beside `scene.glb` fills in what the GLB
  leaves out.

## What comes from where

The GLB carries meshes, the base PBR values (colour, metallic, roughness, clearcoat, sheen,
transmission and IOR, emission and its strength), lights, the camera, and per material
`extras`: `bob_shader`, `bob_color`, `bob_color2`, `bob_scale`. A material's name adds Bob's
preset extras (metal edge tint, brushed anisotropy, concrete and alpine bump).

Everything else is read from the `.pipe` source when the add-on knows it: `bump`, `wear`, `dirt`,
`plank`, `aniso`, `edge`, `lit`, `snow`, `round`, `depth`, photo textures (`texture`, `rough_tex`,
`bump_tex`, `tscale`), area light sizes, sun angle, `world()`, `ground()` and `render()` (size,
tonemap, exposure). From a bare GLB these fall back to Bob's defaults: no bump, no wear or dirt,
1 m area lights, no world and no ground.

## Known limits

- Noise is Blender's Perlin noise, not Bob's value noise, so noise, marble veins, wood grain and
  Voronoi cells have the same scale, colours and character but a different layout.
- `ripple` water: Bob tilts the waves toward the viewer so reflections stretch into streaks; the
  add-on uses a fixed stretched noise bump, which reads as water but not the same streaks.
- `windows`: lit offices are a different random draw, and Bob's smooth glow for far facades is
  left to Blender's pixel filtering.
- `wear` uses the same smudge pattern and a fine grain bump; `dirt` uses Blender's Ambient
  Occlusion node (Cycles only), which is close to Bob's crevice ray but not the same.
- `alpine`: matches well, but the snow line needs `snow=` from the `.pipe`; without it the add-on
  uses Bob's default (35% up the part).
- Physical sky uses Blender's Nishita sky, with brightness scaled by eye; fog, haze and the
  city glow are only approximated, and `lens=` and `bloom=` are not reproduced.
- Brushed metal uses a radial tangent around z; Bob brushes along y on flat faces, and Blender's
  anisotropic highlight is grainier.
- Glass: Bob tints light once on the way in, Blender on the way in and out, so the add-on uses the
  square root of the colour; water's `depth=` becomes a Volume Absorption node (Beer's law, as in
  Bob). Bob has no caustics through glass, Cycles does.
- Blender 4.0 has no ACES view: scenes with Bob's default `aces` tonemap get Filmic, which is a
  little flatter. `agx` scenes get Blender's AgX.
