Bob 1.3

- **Sketches:** draw flat shapes, round their corners, cut and join them, then extrude: `extrude2d(rect2d(60,40) | fillet2d(6) | cut2d(circle2d(5)), 0, 5)`.
- **Smooth blends:** `smooth_add`, `smooth_cut` and `smooth_intersect` let shapes flow into each other.
- **UVs:** `unwrap()` lays a part out flat for picture textures, and the GLB carries the UVs.
- **More files:** Bob now also writes STEP, USDZ, USDA, PLY, OFF, AMF, DAE, X3D and VRML, and reads GLB, glTF, 3MF, PLY and OFF.
- **Drawings:** `--draw part.svg` makes a front, right and top view with hidden lines and sizes.
- **Convert:** `bob convert part.glb part.step --from mm` goes from one format to another.
- **FBX:** `bob-fbx`, a separate download, writes skeletons, clips and shapes to FBX ([how](https://github.com/bndrwe/bob/blob/main/docs/FBX.md)).
- **Checks inside a script:** `assert clearance(a, b) >= 0.2` stops with a message when a part does not fit. Also `connected`, `grounded`, `swing_clear`, `slide_clear` and more.
- **More tools:** `scatter` puts things on a surface, `repair` closes loaded meshes, `deform` can shear and add noise, `sweep` has round caps.
- **Faster:** cuts and joins one after another build up to 30x faster (a plate with 160 cuts: 0.055 s, before 1.68 s), 400 separate parts 3x faster, rendering takes about 5% less time, and walking characters build in 20% less.
- **Fixes:** cuts that end flush with a surface go all the way through on big parts, bevels keep their width on corners that are not square, shells no longer pass through themselves, and mistakes that used to crash now give a clear error.
- **Changed:** `subsurf(crease=true)` now keeps edges sharper than 20 degrees (before: 55), and of two parts with a face in the same plane the one added later shows. `clearance()` gives the right distance for bars that cross.
- **Graphics cards:** people report that the check passed on RTX 2050, 4070 and 4090 laptop cards and on a first AMD card, a Radeon 880M on Linux. AMD, and Metal on the Mac, stay experimental: `bob-gpu check` tests yours.

Thanks to everyone who sent code, ideas and reports: Adam Hamilton, EagleEye-0101, flawnull, kozhini, mattiaburati, passeth, reneleonhardt, SalmanDEmad, ShuaixinHuang, Simon Driescher, sivasaiboggu and YichengQiao.

The proved program for 64-bit Linux is `bob-linux-x86_64` (1,253,449 bytes). Install: see the [README](https://github.com/bndrwe/bob#readme).
