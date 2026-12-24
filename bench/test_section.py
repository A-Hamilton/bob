"""section: the area and loops of a cut, also where corners of the mesh lie on the plane."""
import json
import math
import os
import re
from pathlib import Path
import subprocess
import unittest

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


class Section(unittest.TestCase):
    def cut(self, shape, *heights):
        lines = [f"p = {shape}"] + [f"section(p, {z!r})" for z in heights]
        r = subprocess.run([BOB, "eval", "--json", "-"], input="\n".join(lines) + "\n",
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        found = re.findall(r"area=([-\d.]+) loops=(\d+)", " ".join(json.loads(r.stdout)["log"]))
        self.assertEqual(len(found), len(heights))
        return [(float(area), int(loops)) for area, loops in found]

    def test_corners_on_the_plane(self):
        # Shape, a height with corners on it, and how many loops the cut has.
        for shape, z, loops in (
            ("sphere(1)", 0.0, 1),
            ("icosphere(1)", 0.0, 1),
            ("torus(1, 0.3)", 0.0, 2),
            ("sphere(1) | move(0, 0, 0.5)", 0.5, 1),
            ("box(1) | cut(cyl(0.2, 2))", 0.5, 2),
            ("join(sphere(1), [sphere(1, at=(3, 0, 0))])", 0.0, 2),
        ):
            with self.subTest(shape=shape):
                on, below = self.cut(shape, z, z - 1e-9)
                self.assertEqual(on[1], loops)
                self.assertEqual(on, below)

    def test_torus_is_a_ring(self):
        # The ring between two regular polygons, not the hole in the middle.
        n = 48
        (area, loops), = self.cut(f"torus(1, 0.3, segs={n})", 0.0)
        self.assertEqual(loops, 2)
        self.assertAlmostEqual(area, n / 2 * math.sin(2 * math.pi / n) * (1.3 ** 2 - 0.7 ** 2), places=3)

    def test_flat_faces(self):
        # The cut runs just below the plane.
        self.assertEqual(self.cut("box(1)", 0.5, 0.0, -0.5), [(1.0, 1), (1.0, 1), (0.0, 0)])

    def test_flat_face_after_cuts(self):
        # The cuts leave corners on the top that are on it but for rounding.
        for turn in (0, 21, 49):
            with self.subTest(turn=turn):
                on, below = self.cut(
                    f"box(6,6,1) | cut(cyl(0.5,3,segs=6,at=(1.5,1,0),rot=(0,0,{turn})))"
                    f" | cut(torus(1.5,0.12,segs=10,rings=6,at=(0.5,3,0),rot=(90,0,{turn})))", 0.5, 0.4999999)
                self.assertAlmostEqual(on[0], below[0], places=3)
                self.assertGreater(on[0], 35)

    def test_one_corner_touches(self):
        self.assertEqual(self.cut("cone(0.5, 0, 1)", 0.5, 2.0), [(0.0, 0), (0.0, 0)])

    def test_ridge_only_touches(self):
        # The two sloping faces cut the same edge in opposite directions.
        self.assertEqual(self.cut("cyl(1, 1, axis=x)", 1, 0), [(0.0, 0), (2.0, 1)])
        self.assertEqual(self.cut("torus(1, 0.3)", 0.3), [(0.0, 0)])
        # Removing the retraced edge must not remove a real loop at the same height.
        both = "join(box(1), [cyl(1,1,axis=x,at=(4,0,-.5))])"
        self.assertEqual(self.cut(both, .5), [(1.0, 1)])

    def test_small_gap(self):
        both = "join(box(1), [box(1,at=(1.00000005,0,0))])"
        self.assertEqual(self.cut(both, 0, .5), [(2.0, 2), (2.0, 2)])

    def test_distant_contours(self):
        box = "box(1,at=(1e8,1e8,0))"
        self.assertEqual(self.cut(box, 0, .5), [(1.0, 1), (1.0, 1)])
        self.assertEqual(self.cut(f"join(box(1), [{box}])", 0, .5), [(2.0, 2), (2.0, 2)])

    def test_between_corners_as_before(self):
        self.assertEqual(self.cut("box(1)", 0.25), [(1.0, 1)])
        self.assertEqual(self.cut("torus(1, 0.3)", 0.1)[0][1], 2)


if __name__ == "__main__":
    unittest.main()
