"""The walls of shell() have no holes: they never shrink to nothing at a point or along an edge, where a
reader of the file joins the corners again, and the inside of a closed shell never comes out."""
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()
# No room for the wall where the two halves meet: points, and in the last one an edge.
TIGHT = (
    "cyl(0.25, 2, segs=7, rot=(-102.336,105.428,-110.092), at=(-0.5,-0.25,-0.25)) | mirror(z) | shell(0.05)",
    "cyl(0.258, 0.942, segs=6, rot=(-97.331,5.041,-175.32), at=(-0.25,0.5,0.25)) | mirror(x) | shell(0.05)",
    "cone(0.41, 0.214, 1.464, segs=7, rot=(36.584,-147.414,-129.38), at=(-0.5,-0.25,-0.5)) | mirror(x) | shell(0.08)",
    "box(0.735, 1.319, 0.759, rot=(-109.867,-17.242,148.009), at=(0.5,-0.5,0)) | mirror(x) | shell(0.1)",
)
# The inner surface comes out through the outside; in the last one by about 0.0005 of the size.
THROUGH = (
    "sphere(0.512, segs=7, rot=(46.573,-22.266,-64.004), at=(0.25,0,-0.5)) | mirror(z) | mirror(x) | shell(0.05, open_top=false)",
    "box(1.158, 1.494, 1.006, rot=(0,0,32.119), at=(0.25,0.5,-0.5)) | mirror(z) | cut(cone(0.422, 0.157, 1.193, segs=7, "
    "rot=(0,0,29.631), at=(-0.5,0.5,-0.25))) | shell(0.03, open_top=false)",
)
# A whole wall, though a loose piece of the inner surface lies outside the part.
LOOSE = "cone(0.431, 0.29, 0.911, segs=6, rot=(67.906,49.092,137.936), at=(-0.5,-0.5,0.25)) | mirror(y) | shell(0.1, open_top=false)"
L = "extrude2d([(0,0),(1,0),(1,0.4),(0.4,0.4),(0.4,1),(0,1)], 0.566) | rot(0,0,12.373)"

SHAPE = "extrude2d([(0,0),(1,0),(1,0.4),(0.4,0.4),(0.4,1),(0,1)], "
# Open at the top, and the inner surface comes out through the outside below it.
LEAKS = (
    THROUGH[1].replace(", open_top=false", ""),
    SHAPE + "0.655) | rot(56.893,-88.795,-4.866) | move(0,-0.25,-0.25) | mirror(x) | shell(0.05)",
)
# Whole walls: corners that the cut at the top makes, also where the top is not quite level.
OPEN = (
    SHAPE + "0.566) | rot(0,0,12.373) | move(0.5,0,0.25) | mirror(y) | shell(0.05)",
    SHAPE + "0.534) | rot(-115.819,-91.588,-89.257) | move(0.25,0.5,0.25) | shell(0.05)",
    "torus(1, 0.4) | shell(0.05)",
)


def pinched(path):
    """The places of an OBJ whose faces do not make one round about them."""
    places, after, count = [], defaultdict(dict), defaultdict(int)
    for line in path.read_text().splitlines():
        kind, *words = line.split() or [""]
        if kind == "v":
            places.append(tuple(map(float, words[:3])))
        elif kind == "f":
            face = [places[int(w.split("/")[0]) - 1] for w in words]
            for i, p in enumerate(face):
                after[p][face[(i + 1) % len(face)]] = face[i - 1]
                count[p] += 1
    out = []
    for p, turn in after.items():
        start = at = next(iter(turn))
        steps = 0
        while steps < count[p]:
            at, steps = turn.get(at), steps + 1
            if at is None or at == start:
                break
        if at != start or steps != count[p]:
            out.append(p)
    return out


class ShellPoints(unittest.TestCase):
    def shell(self, script):
        with TemporaryDirectory() as d:
            out = Path(d) / "p.obj"
            r = subprocess.run([BOB, "eval", "--full", "--out", out, "-"], input=f"p = {script}\n", text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            j = json.loads(r.stdout)
            self.assertTrue(j["parts"]["p"]["watertight"])
            return pinched(out), "left solid" in " ".join(j["warnings"] + j["log"])

    def test_no_wall_shrinks_to_a_point(self):
        for script in TIGHT:
            with self.subTest(script):
                self.assertEqual(self.shell(script), ([], True))

    def test_the_inside_does_not_come_out(self):
        for script in THROUGH:
            with self.subTest(script):
                self.assertEqual(self.shell(script), ([], True))

    def test_whole_walls_stay(self):
        for script in (LOOSE, "torus(1, 0.4) | shell(0.05, open_top=false)", L + " | shell(0.05, open_top=false)"):
            with self.subTest(script):
                self.assertEqual(self.shell(script), ([], False))

    def test_an_open_shell_does_not_leak_below_its_top(self):
        for script in LEAKS:
            with self.subTest(script):
                self.assertEqual(self.shell(script), ([], True))

    def test_open_shells_with_whole_walls_stay(self):
        for script in OPEN:
            with self.subTest(script):
                self.assertEqual(self.shell(script)[1], False)

    def test_a_wall_needs_a_thickness(self):
        for call, value in (("shell(0)", "0"), ("shell(-0.05)", "-0.05"), ("solidify(0)", "0")):
            with self.subTest(call):
                r = subprocess.run([BOB, "eval", "-"], input=f"p = box(1) | {call}\n", text=True, capture_output=True, timeout=60)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(f"must be above 0, not {value}", r.stdout + r.stderr)

    def test_a_wall_of_almost_nothing_ends(self):
        # The result has no corners, but the surfaces that it is made from have many.
        subprocess.run([BOB, "eval", "-"], input="p = torus(1, 0.4, segs=64, rings=32) | shell(1e-9)\n", text=True, capture_output=True, timeout=60)

    def test_a_thinner_wall_has_room(self):
        self.assertEqual(self.shell(TIGHT[0].replace("0.05)", "0.04)")), ([], False))

    def test_halves_that_touch_as_drawn_are_hollowed(self):
        points, solid = self.shell(L + " | mirror(y) | shell(0.05)")
        self.assertEqual((sorted(points), solid), ([(0.0, 0.0, 0.0), (0.0, 0.0, 0.566)], False))


if __name__ == "__main__":
    unittest.main()
