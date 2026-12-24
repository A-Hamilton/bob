#!/usr/bin/env python3
"""Drawings as SVG: three views with outlines, hidden lines and the size over all."""

import os
import re
import subprocess
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

BOB = os.environ.get("BOB") or str(Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")
NS = "{http://www.w3.org/2000/svg}"


def bob(*args, script=None):
    return subprocess.run([BOB, *map(str, args)], input=script, text=True, capture_output=True, timeout=20)


def lines(path):
    """The lines of a path, each with the lower end first, once each."""
    found = re.findall(r"M(\S+) ([^L]+)L(\S+) ([^M]+)", path.get("d"))
    out = set()
    for a, b, c, d in (map(float, f) for f in found):
        if (a, b) != (c, d):
            out.add(tuple(sorted([(round(a, 1), round(-b, 1)), (round(c, 1), round(-d, 1))])))
    return out


class Drawing(unittest.TestCase):
    def draw(self, script, *options):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "x.svg"
            run = bob("eval", "--scene", *options, "--draw", out, "-", script=script)
            self.assertEqual(run.returncode, 0, run.stderr)
            root = ET.parse(out).getroot()
        views, sizes = [], []
        for g in root.iter(NS + "g"):
            paths = g.findall(NS + "path")
            if len(paths) == 2:
                views.append([lines(p) for p in paths])
            else:
                sizes.append(g.find(NS + "text").text)
        self.assertEqual(len(views), 3)
        return views, sizes

    def box(self, w, h, x=0.0, y=0.0):
        a, b, c, d = (x, y), (x + w, y), (x, y + h), (x + w, y + h)
        return {(a, b), (c, d), (a, c), (b, d)}

    def test_a_block_with_a_pocket(self):
        views, sizes = self.draw('units("cm"); p = box(4,2,3) | cut(box(2,1,1,at=(0,0,1)))')
        self.assertEqual(sizes, ["4 cm", "2 cm", "3 cm"])
        # 30 mm of paper to 1 cm. The pocket is hidden from the front and the right, but seen from above.
        for (hidden, seen), (w, h), (x, y, a, b) in zip(views, [(120, 90), (60, 90), (120, 60)], [(30, 60, 60, 30), (15, 60, 30, 30), (30, 15, 60, 30)]):
            pocket = self.box(a, b, x, y)
            top = ((float(x), 90.0), (float(x + a), 90.0))
            if h == 60:
                self.assertEqual(seen, self.box(w, h) | pocket)
            else:
                # Its rim lies in the top edge.
                self.assertEqual(seen - {top}, self.box(w, h))
                self.assertEqual({l for l in hidden if l not in self.box(w, h)} - {top}, pocket - {top})

    def test_lines_end_where_something_is_in_front(self):
        # A bar behind a post, of which 1 stands out on each side.
        views, _ = self.draw('units("mm"); post = box(2,2,6); bar = box(4,1,1,at=(0,3,0))')
        hidden, seen = views[0]
        for y in (50.0, 70.0):
            for x in (0.0, 60.0):
                self.assertIn(((x, y), (x + 20, y)), seen)
            self.assertIn(((20.0, y), (60.0, y)), hidden)

    def test_round_sides_have_no_lines_but_their_outline(self):
        views, _ = self.draw('units("mm"); p = cyl(r=1,h=2,segs=48)')
        (hidden, seen), _, (_, above) = views
        upright = {l for l in seen | hidden if l[0][0] == l[1][0]}
        self.assertEqual({l[0][0] for l in upright}, {0.0, 120.0})
        self.assertEqual(len(above), 48)

    def test_convert_and_errors(self):
        with TemporaryDirectory() as folder:
            mesh, out = Path(folder) / "a.obj", Path(folder) / "a.svg"
            mesh.write_text("v 0 0 0\nv 0 1 0\nv 1 0 0\nf 1 2 3\n")
            run = bob("convert", mesh, out, "--from", "in")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(">1 in<", out.read_text())
            run = bob("eval", "--draw", out, "-", script="x = 1")
            self.assertEqual(run.returncode, 1)


if __name__ == "__main__":
    unittest.main()
