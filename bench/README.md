# Benchmarks and tests

- `python3 bench/test_fbx.py` checks the optional FBX build's records, animation and CLI. See the [FBX guide](../docs/FBX.md#verification)
  for an independent reimport with Blender. Set `BOB` to the build under test.
- `python3 bench/compare.py` checks every part in `bench/tasks` against Sculta (volume,
  watertightness, components, genus) and times both.
- `python3 bench/blender_bench.py` adds Blender and writes `results/BLENDER.md` and `results/blender.json`.
- `python3 bench/figures.py` redraws `results/figures/benchmarks.pdf`, and
  `python3 bench/summary_card.py` redraws `results/figures/summary.png`.
- `python3 bench/compat.py` runs Sculta's own examples, doc snippets and test scripts (from a
  Sculta checkout in `SCULTA_SRC`) plus fuzz parts through both engines and prints the share
  that match, grouped by why the rest do not.
- `BOB=... OLD_BOB=... python3 bench/tokens.py` counts the tokens that an AI agent spends on ten whole jobs with two versions of
  Bob, from a shell and through MCP. It says how it counts and what it leaves out.
- `bench/tests.sh` runs the regression suite: tasks, handmade cases in `bench/cases` and fuzz seeds.
- `bench/fp_jitter.patch` makes every float operation 1 to 4 ulp off (see its header), to check that
  the suite still passes when arithmetic comes out slightly differently, as on another CPU or emulator.

## Prerequisites

- Python packages for the figure scripts: `pip install -r bench/requirements.txt` (matplotlib;
  numpy and Pillow only for `docs/render_compare/run_compare.py`'s side-by-side images).
- A Sculta binary: point `SCULTA` at it. `compare.py` defaults to `sculta` on your PATH; `tests.sh`,
  `fuzz.py` and `compat.py` default to a path under `/home/user`, so set the variable elsewhere.
- Blender benchmarks: Blender 4.0.2 and GNU time (`apt install blender time`). `fuzz.py` and
  `blender_bench.py` are Linux-only (resource limits, `wait4`, `ldd`).
- HDR examples (`examples/hdri_lighting.pipe`, `examples/wear_and_dirt.pipe`, `bench/photoreal/*.pipe`)
  need the environment maps from `bench/photoreal/fetch_hdr.sh`, which downloads them into the
  gitignored `bench/photoreal/hdr/`.

## Known differences from Sculta

`compat.py` and the fuzzer's Sculta check flag these, but in each Bob is the one closer to the
exact solid, or the two engines settle a borderline case in different, equally valid ways:

- **Shells.** Bob hollows a convex solid exactly (its face planes moved in by t) and offsets
  each vertex along its face planes otherwise. Sculta moves each vertex along an averaged normal
  with a clamped miter, so its walls are uneven: a 32-sided cone shelled 0.7 thick comes out 2%
  heavier in Sculta (Bob 406.07, Sculta 414.94, a Monte Carlo estimate of the exact shell 405.97),
  and an octagonal cylinder shelled 0.05 thick 10% heavier. On twisted lofts Sculta's offset can
  fold through itself (a turned square duct: Bob 2.365, Sculta 2.785, exact about 2.378).
- **Twist deform.** Bob subdivides finer, so a twisted box keeps its volume (0.7 x 0.7 x 3 turned
  90 degrees: exact 1.47, Bob 1.4676, Sculta 1.4930).
- **Bevel width.** A chamfer wider than half the edges next to it is held at that half, which on a
  cube makes an octahedron at w = 0.5. Sculta clamps by its own rules (box(1) | bevel(all, 0.8):
  Bob 0.1667, Sculta 0.4078, with w = 0.45 and 0.5 also giving 0.4078).
- **bevel(all).** Bob bevels the edges sharper than 30 degrees; Sculta bevels every edge,
  including the facet edges of a cylinder or sphere (cyl(0.75, 1, segs=16) | bevel(all, 0.1):
  Bob 1.6965, Sculta 1.6508).
- **Tangent contact.** Where one solid only touches another's face along a line, Bob's boolean
  treats the face as moved out by a hair and Sculta as moved in: a box with a hole whose top edge
  touches the top face is a ring (genus 1) in Bob and a C shape (genus 0) in Sculta, same volume.
