# Benchmarks and tests

- `python3 bench/compare.py` checks every part in `bench/tasks` against Sculta (volume,
  watertightness, components, genus) and times both.
- `python3 bench/blender_bench.py` adds Blender and writes `results/BLENDER.md` and `results/blender.json`.
- `python3 bench/figures.py` redraws `results/figures/benchmarks.pdf`, and
  `python3 bench/summary_card.py` redraws `results/figures/summary.png`.
- `bench/tests.sh` runs the regression suite: tasks, handmade cases in `bench/cases` and fuzz seeds.

## Prerequisites

- Python packages for the figure scripts: `pip install -r bench/requirements.txt` (matplotlib;
  numpy and Pillow only for `docs/render_compare/run_compare.py`'s side-by-side images).
- A Sculta binary: point `SCULTA` at it. `compare.py` defaults to `sculta` on your PATH; `tests.sh`
  and `fuzz.py` default to a path under `/home/user`, so set the variable elsewhere.
- Blender benchmarks: Blender 4.0.2 and GNU time (`apt install blender time`). `fuzz.py` and
  `blender_bench.py` are Linux-only (resource limits, `wait4`, `ldd`).
- HDR examples (`examples/hdri_lighting.pipe`, `examples/wear_and_dirt.pipe`, `bench/photoreal/*.pipe`)
  need the environment maps from `bench/photoreal/fetch_hdr.sh`, which downloads them into the
  gitignored `bench/photoreal/hdr/`.
