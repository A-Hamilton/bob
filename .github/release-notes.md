Bob 1.3.1

- **Faster:** gears, arches, simplified meshes and bent or twisted parts build faster. Parts with many gears take less than half the time, bent and twisted parts about a third.
- **Better bends:** `deform` makes far fewer triangles and is closer to the exact shape when it bends or twists.
- **Closed parts:** spheres with many overlapping cuts could end up with one open edge. They are now closed.
- **Sections:** `section()` at the height of a flat face that was cut gives the right area.
- **Older processors:** Bob now also runs on Intel and AMD processors without AVX2, on Linux and Windows. The installers pick the right file. These two programs give the same models but take 1.5 to 2 times as long, and are not proved.
- **Lofts:** a cut through a loft with twisted sides leaves a closed part, and such parts build up to 2.6 times as fast.
- **Renders:** pictures with fog, snow, rain or a sky no longer have slightly wrong colors at the right edge.
- **GLB tools:** two meshes with the same name keep their own shapes, and a part shared by two scenes stays in both.
- **Color converter:** `tools/srgb_convert.py` warns about colors given as a formula, which it cannot convert.
- **Changed:** GLB files are now in metres, as the format asks, also for scripts with `units("mm")`. Such a part arrives 1000 times smaller than before, at its true size. If you scaled it down yourself, stop doing that.
- **Changed:** with `--no-strict`, an outline in `extrude2d` that crosses itself is filled by the odd-even rule.

Thanks to Rene Leonhardt, sep-zxy, eyverop and Simon Driescher for the fixes.

The proved program for 64-bit Linux is `bob-linux-x86_64` (1,265,737 bytes). Install: see the [README](https://github.com/bndrwe/bob#readme).
