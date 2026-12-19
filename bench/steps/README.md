# Step-by-step timings

Data behind Figure 5 in `results/figures/benchmarks.pdf`, written to `results/steps.json`.

- `<part>_<k>.pipe`: the part's script cut off after step k. `time_pipe.py` runs each one 21
  times on Bob and on Sculta (formerly Forma), alternating which goes first, and takes the median
  of build + write GLB, from process launch to exit. Run it from this folder.
- `time_<part>.py`: Blender 4.0.2 bpy scripts that print a time stamp after each step.
  `time_blender.py` runs each one 10 times and keeps the median of the last 9.
