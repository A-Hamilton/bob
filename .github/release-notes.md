Bob 1.3.1

- **Render fast:** `--fast`, or `render(fast=true)`, draws the picture instead of ray tracing it. Tell your agent "render fast" and it uses it by itself. For drafts, quick looks and long videos; it leaves out motion blur, lens blur, snow and rain and says so.
- **Fewer tokens:** an agent that follows Bob's own guide needs about 23 % fewer tokens than with 1.3 over ten typical jobs. `bob spec gear` explains one name instead of a whole topic, and through MCP a script is sent once and after that only its changes.
- **Cleaner models:** flat faces with holes and curved cuts get even triangles instead of long thin fans, and often far fewer: a pipe flange went from 6,722 to 2,922, a set of gears from 12,400 to 6,552.
- **Better bevels:** `bevel` after `inset` leaves no small pieces at the corners, and one cut that fails no longer costs the other edges their bevel.
- **Faster pictures:** renders take about 17 % less time on average over 15 test scenes, with less noise.
- **Faster video:** animations take about 14 % less time on average over 8 test scenes, with less flicker in most. The best of them renders 1.5 times as fast.
- **Cleaner fur:** the colored specks in shaded fur are gone.
- **Less memory:** scenes with many parts or photo textures need up to three quarters less memory to render, and characters and trees build faster.
- **View as a page:** `bob-live scene.pipe --page scene.html` saves your model as one file to open and turn around in any browser. You can send the file to others too.
- **Faster:** gears, arches, simplified meshes and bent or twisted parts build faster. Gears take about half the time, bent and twisted parts about a third.
- **Better bends:** `deform` makes far fewer triangles and is closer to the exact shape when it bends or twists.
- **Closed parts:** spheres with many overlapping cuts could end up with one open edge. They are now closed.
- **Sections:** `section()` at the height of a flat face that was cut gives the right area.
- **Older processors:** Bob now also runs on Intel and AMD processors without AVX2, on Linux and Windows. The installers pick the right file. These two programs give the same models but take 1.5 to 2 times as long, and are not proved.
- **Lofts:** a cut through a loft with twisted sides leaves a closed part, and such parts build up to 2.6 times as fast.
- **Renders:** pictures with fog, snow, rain or a sky no longer have slightly wrong colors at the right edge.
- **GLB tools:** two meshes with the same name keep their own shapes, and a part shared by two scenes stays in both.
- **Outlines:** growing an outline that has a nearly straight corner no longer loses a piece of it.
- **Warnings:** `smooth_add`, `smooth_cut` and `smooth_intersect` say so when `voxel_size` is finer than they can use, as `remesh` does.
- **Color converter:** `tools/srgb_convert.py` warns about colors given as a formula, which it cannot convert.
- **Changed:** GLB files are now in metres, as the format asks, also for scripts with `units("mm")`. Such a part arrives 1000 times smaller than before, at its true size. If you scaled it down yourself, stop doing that.
- **Changed:** with `--no-strict`, an outline in `extrude2d` that crosses itself is filled by the odd-even rule.

Thanks to Rene Leonhardt, sep-zxy, eyverop, Simon Driescher, santoshtanugula and JaytheEternal for fixes, ideas and reports.

The proved program for 64-bit Linux is `bob-linux-x86_64` (1,273,785 bytes). Install: see the [README](https://github.com/bndrwe/bob#readme).
