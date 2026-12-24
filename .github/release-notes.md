Bob 1.3.1

- **Faster:** gears, arches, simplified meshes and bent or twisted parts build faster. Parts with many gears take less than half the time, bent and twisted parts about a third.
- **Better bends:** `deform` makes far fewer triangles and is closer to the exact shape when it bends or twists.
- **Closed parts:** spheres with many overlapping cuts could end up with one open edge. They are now closed.
- **Sections:** `section()` at the height of a flat face that was cut gives the right area.
- **Renders:** pictures with fog, snow, rain or a sky no longer have slightly wrong colors at the right edge.
- **GLB tools:** two meshes with the same name keep their own shapes, and a part shared by two scenes stays in both.
- **Changed:** with `--no-strict`, an outline in `extrude2d` that crosses itself is filled by the odd-even rule.

Thanks to Rene Leonhardt and sep-zxy for the fixes.

The proved program for 64-bit Linux is `bob-linux-x86_64` (1,261,641 bytes). Install: see the [README](https://github.com/bndrwe/bob#readme).
