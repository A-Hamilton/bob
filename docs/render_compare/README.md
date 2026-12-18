# Bob vs Blender Cycles

Scene: a red dielectric sphere (roughness 0.4) and a rotated metal cube
(roughness 0.3) on a grey ground plane, one 1.5 m square area light of
300 W, uniform world (0.1, 0.1, 0.12). Bob: `scene.pipe`. Cycles:
`blender_scene.py` (Blender 4.0.2, CPU, 4 threads, adaptive sampling off,
6 bounces, Standard view transform; Bob uses `tonemap="none"`).
`run_compare.py` runs both and writes the images and `results.json`.

`side_by_side_raw.png`: Bob left, Cycles right, 640x480, 64 spp, no
denoising.

## What matches

* Overall exposure, light falloff, the area light's soft shadow and the
  highlight shape on the sphere agree closely. Light units match Cycles:
  area lights emit P / (pi A) radiance, point lights P / (4 pi) W/sr,
  sun strength is irradiance in W/m2.
* Before the fixes in this branch Bob showed white speckles on the floor
  next to the metal cube and on the sphere's shadowed side. GGX
  visible-normal sampling and a Filter Glossy style roughness boost after
  diffuse bounces brought that noise close to what Cycles shows.

## What differs

* At equal samples Bob is still somewhat noisier than Cycles. Cycles uses
  low-discrepancy (Sobol/PMJ) sample patterns and a light tree; Bob uses
  plain random numbers and samples every light at every vertex.
* Bob's metal is single-scatter GGX, so rough metal loses a few percent of
  energy (white furnace: 0.47 vs 0.50 at roughness 0.5). Cycles uses
  multiscatter GGX.

## Timings

The machine was shared with other jobs the whole time (load average 7 to
9 on 4 cores), so wall times are only rough. The full `run_compare.py`
run (64 spp, 2 repeats) was stopped before it finished, so
`results.json` was not written. One earlier measurement at 640x480, 16 spp,
no denoising, back to back:

| | whole process wall | render only |
|---|---|---|
| Bob | 2.4 s | (not separated in that run) |
| Blender Cycles | 8.1 s | 7.2 s |

Rerun `python3 docs/render_compare/run_compare.py --spp 64 --reps 3` on an
idle machine for numbers worth quoting.
