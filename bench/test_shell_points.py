"""The walls of shell() never shrink to nothing at a point or along an edge. A reader of the file joins
the corners there again, so a part that Bob calls watertight would not be."""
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
L = "extrude2d([(0,0),(1,0),(1,0.4),(0.4,0.4),(0.4,1),(0,1)], 0.566) | rot(0,0,12.373)"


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

    def test_a_thinner_wall_has_room(self):
        self.assertEqual(self.shell(TIGHT[0].replace("0.05)", "0.04)")), ([], False))

    def test_halves_that_touch_as_drawn_are_hollowed(self):
        points, solid = self.shell(L + " | mirror(y) | shell(0.05)")
        self.assertEqual((sorted(points), solid), ([(0.0, 0.0, 0.0), (0.0, 0.0, 0.566)], False))


if __name__ == "__main__":
    unittest.main()
