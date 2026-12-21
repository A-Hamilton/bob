# Opt-in OBJ `vt` corner-UV mapping (CPU renderer)

Bob's photo maps (`texture=`, `rough_tex=`, `bump_tex=`) use world-space box (triplanar) projection by default so procedural solids need no UVs. This opt-in feature lets the CPU path tracer sample `texture=` and `rough_tex=` directly from an imported OBJ's `vt` corner UVs when `uv=true` is passed to `mat()`.

## Usage

```text
panel = load("panel.obj") | mat("sample", texture="albedo.hdr", uv=true)
panel = load("panel.obj") | mat("metal", metallic=1, rough_tex="rough.hdr", uv=true)
```

- Default is `uv=false`: existing triplanar projection and input behavior are unchanged.
- `uv=true` uses OBJ `vt` coordinates directly (no `tscale` division, no `w/h` aspect warp), with V-up flipped to top-row-first Radiance `.hdr` images, repeat wrapping, and periodic bilinear filtering across tile borders (including `u=0/1`, `v=0/1`, and negative coordinates; `decode_hdr` requires `w.min(h) >= 2`). Default triplanar sampling (`uv=false`) keeps its existing `texel()`/`bil()` behavior unchanged.
- `load("file.obj")` keeps corner UV indices separate from welded 3D position vertices, so UV seams remain sharp even when vertices are welded or smooth normals are enabled. `UvMap` is shared via `Arc`, so cloning the UV handle is O(1) (cloning a `Mesh` itself still clones `verts` and `faces`).
- `join()` detaches a shared `UvMap` at most once into a single owned accumulator buffer and appends subsequent meshes linearly before re-wrapping in `Arc`.
- When the first face lacks `vt`, temporary face-UV arrays are not allocated; OBJs with late partial or invalid `vt` drop earlier temporary arrays.
- Convex collinear centroid fans pre-multiply each UV coordinate by `1/k` before summing to reduce overflow risk (extreme finite values can still overflow due to rounding).
- Negative `vt` indices (relative to `vt` lines seen so far), `vt u v w` (ignoring `w`), `vt u` (defaulting `v=0`), and trailing `#` comments on `vt` lines are supported. Empty `vt` and `vt#comment` lines retain an invalid placeholder slot so later `vt` indices never shift.
- Rigid/affine transforms, `yup=true`, negative-scale winding reversal, `orient()`, `split_warped()`, `join()` of two UV-complete meshes, warped quads, convex collinear centroid fans, and non-convex ear-clipping preserve corner UVs.

## Explicit rejections (no silent mis-render)

When `uv=true` is set, rendering fails cleanly before loading images or writing render files (export files such as GLB can still be written earlier in `eval --out ... --render ...`) if:

- The mesh has no UVs (procedural primitives, STL, or OBJ without `vt`).
- The ground plane sets `uv=true`.
- `bump_tex=` is combined with `uv=true` (UV tangent-space bump is not implemented yet).
- The OBJ references `vt` on only some face corners (`partial`), or mixes UV and non-UV meshes with `join()`.
- A referenced `vt` index is `0`, non-numeric, out of range, or points to a non-finite/non-numeric coordinate.
- A topology-changing operation (`bevel`, `bevel_revolve`, `shell`, `subsurf`, `deform`, CSG boolean rebuilds including large-mesh `boolean_near`, `fix_tjunctions`, `tri_copy`, etc.) dropped the mesh's UVs.

OBJs with partial or invalid `vt` data continue to load as before when `uv=true` is **not** set.

## Scope & limits

- CPU path tracer only. The experimental Metal build rejects `uv=true` on non-transparent frames before loading images and suggests `--cpu`. Transparent frames (`transparent=true`) continue to use Bob's existing CPU fallback under `--gpu`; this is not GPU UV support. OptiX does not implement UV sampling and only forwards GLB export warnings (or reports a ground approximation if `ground(uv=...)` is set).
- GLB, OBJ, and STL exports remain unchanged and omit UVs (so Blender continues to rebuild photo maps with box projection). Exporting a part with `uv=true` emits a warning, including on multi-frame renders.
- No new image formats (Radiance `.hdr` only, via `tools/totex.py`).
- No UV unwrapping or UV export.

## Verification

Run the synthetic test suite (set `BOB_RENDER_LOCK=/path/to/lock` on POSIX if serializing concurrent render processes):

```sh
BOB=/path/to/bob python3 bench/test_obj_uv.py -v
```
