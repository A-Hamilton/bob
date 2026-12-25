"""Triangles of flat faces in a GLB: even ones, no more than needed, the solid as it was.
Run with BOB=/path/to/bob python3 bench/test_even_faces.py."""
import collections
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def least_angle(a, b, c):
    out = 180
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = sub(q, p), sub(r, p)
        out = min(out, math.degrees(math.atan2(math.sqrt(dot(cross(u, v), cross(u, v))), dot(u, v))))
    return out


class EvenFaces(unittest.TestCase):
    def part(self, source):
        """What bob says of the solid, and each triangle of its GLB as three (point, normal)."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "part.glb"
            p = subprocess.run([BOB, "eval", "--full", "--out", path, "-"], input=source, text=True, capture_output=True, check=True)
            (said,) = json.loads(p.stdout)["parts"].values()
            raw = path.read_bytes()
        n = struct.unpack_from("<I", raw, 12)[0]
        doc = json.loads(raw[20:20 + n])

        def values(i):
            a = doc["accessors"][i]
            v = doc["bufferViews"][a["bufferView"]]
            kind, size = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}[a["componentType"]]
            k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
            at = 28 + n + v.get("byteOffset", 0) + a.get("byteOffset", 0)
            step = v.get("byteStride") or size * k
            return [struct.unpack_from("<%d%s" % (k, kind), raw, at + i * step) for i in range(a["count"])]

        out = []
        for m in doc["meshes"]:
            for q in m["primitives"]:
                pos, nrm = values(q["attributes"]["POSITION"]), values(q["attributes"]["NORMAL"])
                idx = [i[0] for i in values(q["indices"])]
                out += [[(pos[i], nrm[i]) for i in idx[t:t + 3]] for t in range(0, len(idx), 3)]
        return said, out

    def solid(self, source):
        """The triangles, after a look whether they enclose the volume that bob gives."""
        said, ts = self.part(source)
        self.assertTrue(said["watertight"])
        sides = collections.Counter()
        volume = 0
        for t in ts:
            a, b, c = (p for p, _ in t)
            volume += dot(a, cross(b, c)) / 6
            sides.update([(a, b), (b, c), (c, a)])
        for (a, b), n in sides.items():
            self.assertEqual((n, sides[b, a]), (1, 1))
        self.assertAlmostEqual(volume / said["volume"], 1, 5)
        return ts

    def thin(self, ts, under):
        return sum(least_angle(*(p for p, _ in t)) < under for t in ts)

    def test_plate_with_holes(self):
        # A cap with 15 holes of 32 sides was a fan of slivers from one hole to the next.
        ts = self.solid("a = box(100,60,6) | cut(cyl(3,10,segs=32),at=[(i*20-40,j*20-20,0) for i in range(5) for j in range(3)])")
        # Some stay: from the points of one hole across to the next, or to the corners.
        self.assertLess(self.thin(ts, 1), 0.1 * len(ts))
        # The least there can be: corners - 2 + 2 for each hole on the caps, 2 for each wall.
        self.assertEqual(len(ts), 2 * (4 + 15 * 32 - 2 + 2 * 15) + 2 * (4 + 15 * 32))

    def test_round_cap(self):
        # Halved again and again, not a fan from one corner.
        ts = self.solid("a = cyl(1,1,segs=64)")
        self.assertEqual(len(ts), 62 * 2 + 128)
        fans = collections.Counter(p for t in ts for p, _ in t)
        self.assertLess(max(fans.values()), 20)

    def test_needless_points(self):
        # The holes and the bevel leave points on the flat faces and straight edges of a flange that
        # nothing needs; with them it has 6722 triangles.
        ts = self.solid("a = cyl(30,6,segs=64,z0=0) | add(cyl(15,40,segs=48,z0=0)) | cut(cyl(12,60,segs=48,z0=-5)) | "
                        "cut(cyl(3,10,segs=24,z0=-1),at=[(23*cos(k*pi/3),23*sin(k*pi/3),0) for k in range(6)]) | bevel(outer_rim,1,segs=2)")
        self.assertLess(len(ts), 3000)
        self.assertLess(self.thin(ts, 1), 100)

    def test_fans_that_a_cut_leaves(self):
        # The caps of a gear with a bore come out of the cut as triangles, most from one corner.
        ts = self.solid("a = gear(20, 1, 3) | cut(cyl(2,20,segs=48))")
        corners = collections.Counter(tuple(round(x, 6) for x in p) for t in ts for p, _ in t)
        self.assertLess(max(corners.values()), 30)

    def test_flat_stays_flat(self):
        # The corners of a large face next to small round edges keep its normal to 2 degrees.
        ts = self.solid("a = box(10,10,2) | cut(box(4,4,9)) | bevel(all,0.1,segs=3)")
        seen = 0
        for t in ts:
            a, b, c = (p for p, _ in t)
            n = cross(sub(b, a), sub(c, a))
            l = math.sqrt(dot(n, n))
            if l > 4:
                seen += 1
                for _, m in t:
                    self.assertGreater(dot(n, m) / l / math.sqrt(dot(m, m)), math.cos(math.radians(2)))
        self.assertGreater(seen, 5)

    def test_surface_kept(self):
        for source in (
            "a = box(2,2,2) | cut(sphere(1.2,segs=24))",
            "a = extrude2d([(0,0),(5,0),(5,1),(1,1),(1,4),(5,4),(5,5),(0,5)],0,2) | cut(cyl(0.3,9,segs=20),at=[(0.5,2,0),(3,0.5,0)])",
            "a = box(3,3,1) | cut(array(box(0.1,2,2), 12, (0.2,0,0)), at=(-1.1,0,0)) | bevel(all,0.01)",
            "a = box(3,1.6,0.1) | cut(array(box(0.1,1.2,0.4), 10, (0.25,0,0)), at=(-1.125,0,0))",
            "a = cyl(1,2,segs=48) | cut(cyl(0.6,3,segs=48)) | cut(cyl(0.3,3,segs=24,axis=x))",
        ):
            with self.subTest(source):
                self.assertEqual(self.thin(self.solid(source), 1e-4), 0)

    def test_point_given_twice(self):
        # Two sides of no length in the outline: no walls there, and no flat triangles.
        ts = self.solid("a = extrude2d([(0,0),(2,0),(2,0),(2,1),(1,1),(0,1),(0,0)],0,1)")
        self.assertEqual(len(ts), 12)


if __name__ == "__main__":
    unittest.main()
