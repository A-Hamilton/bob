# Benchmarks and tests

- `python3 bench/compare.py` checks every part in `bench/tasks` against Sculta (volume,
  watertightness, components, genus) and times both.
- `python3 bench/blender_bench.py` adds Blender and writes `results/BLENDER.md` and `results/blender.json`.
- `python3 bench/figures.py` redraws `results/figures/benchmarks.pdf`, and
  `python3 bench/summary_card.py` redraws `results/figures/summary.png`.
- `python3 bench/compat.py` runs Sculta's own examples, doc snippets and test scripts (from a
  Sculta checkout in `SCULTA_SRC`) plus fuzz parts through both engines and prints the share
  that match, grouped by why the rest do not.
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
