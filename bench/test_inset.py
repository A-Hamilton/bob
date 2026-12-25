"""inset() takes a flat side as one, however many faces it is made of. Run with BOB=/path/to/bob."""
import json
import os
from pathlib import Path
import subprocess
import unittest

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


def run(source):
    r = subprocess.run([BOB, "eval", "--json", "--full", "-"], input=source, text=True, capture_output=True, timeout=30)
    return json.loads(r.stdout)


class Inset(unittest.TestCase):
    def parts(self, source):
        d = run(source)
        self.assertTrue(d["ok"], d)
        for p in d["parts"].values():
            self.assertTrue(p["watertight"])
        return d["parts"]

    def test_faces_of_one_plane_are_one_side(self):
        p = self.parts("""
joined = (box(2,2,.2) + box(1,2,.2, at=(1.5,0,0))) | inset(top, .1, -.05)
whole = box(3,2,.2, at=(0.5,3,0)) | inset(top, .1, -.05)
turned = (box(2,2,.2) + box(1,2,.2, at=(1.5,0,0))) | rot(20,30,40) | inset(top, .1, -.05)
twice = box(1) | inset(top, .1) | inset(top, .02, .2)
once = box(1) | inset(top, .02, .2)
""")
        for a, b in (("joined", "whole"), ("turned", "whole"), ("twice", "once")):
            self.assertAlmostEqual(p[a]["volume"], p[b]["volume"], places=9)

    def test_hole_gets_a_border_too(self):
        p = self.parts("""
flat = (box(2,2,.2) - box(.6,.6,1)) | inset(top, .05)
low = (box(2,2,.2) - box(.6,.6,1)) | inset(top, .05, -.1)
round = (box(2,2,.2) - cyl(.3,1)) | inset(top, .05)
two = (box(2,2,.2) - box(.3,.3,1) - box(.3,.3,1,at=(.6,.6,0))) | inset(top, .05, .1)
""")
        self.assertAlmostEqual(p["flat"]["volume"], .728, places=9)
        # Frusta of height 0.1: from 2 to 1.9 wide outside, from 0.6 to 0.7 inside.
        cone = lambda a, b: .1 / 3 * (a * a + a * b + b * b)
        self.assertAlmostEqual(p["low"]["volume"], .728 - cone(1.9, 2) + cone(.6, .7), places=9)
        self.assertEqual([p[k]["genus"] for k in ("flat", "low", "round", "two")], [1, 1, 1, 2])

    def test_no_room(self):
        for s in ("(box(2,2,.2) - cyl(.3,1)) | inset(top, .36)", "(box(2,2,.2) - cyl(.3,1)) | inset(top, .9)",
                  "(box(2,2,.2) - cyl(.3,1,at=(-.35,0,0)) - cyl(.3,1,at=(.35,0,0))) | inset(top, .06)", "box(1) | inset(top, .6)"):
            d = run("p = " + s + "\n")
            self.assertFalse(d["ok"], s)
            self.assertIn("no room for a border this wide", d["error"])

    def test_bevel_after_insets(self):
        # The borders of recesses that slope are hollow where they meet, on lines that run out at the
        # corners of the box. What fills those lines stood out from the corners by 0.6 of the bevel.
        for sel in ("all", "concave"):
            for w in (.002, .01, .02):
                p = run(f"p = box(1,1,1,z0=0) | inset(sides,0.12,-0.05) | inset(top,0.12,-0.05) | bevel({sel},{w})\n")["parts"]["p"]
                self.assertTrue(p["watertight"])
                self.assertAlmostEqual(p["volume"], .8052, delta=.3 * w)
                for lo, hi in zip(p["bbox_min"], (-.5, -.5, 0)):
                    self.assertGreaterEqual(lo, hi - 1e-9)
                for lo, hi in zip(p["bbox_max"], (.5, .5, 1)):
                    self.assertLessEqual(lo, hi + 1e-9)

    def test_bevel_goes_on_after_a_bad_cut(self):
        # A few of the 212 cuts and fills here would open the part. All the others stay: with most of them
        # left out its volume is that of the plain part, 1.6494.
        p = run("""
a = torus(0.931236, 0.3724944, segs=24, rings=4, at=(0.177494, -0.015857, -0.551798))
b = torus(0.536187, 0.25, segs=6, rings=12, rot=(30, 180, 30), at=(0.345321, 0.587744, 0.074525)) | mirror(z)
c = cyl(0.564774, 1.74194, segs=24, axis=x, at=(-0.693931, 0.567618, 0.57796))
d = sphere(0.411453, segs=24, rings=3, rot=(52.115, -16.888, -49.474), at=(-0.74832, 0.197643, -0.747334))
p = a | cut(b) | cut(c) | add(d) | bevel(all, 0.02)
""")["parts"]["p"]
        self.assertTrue(p["watertight"])
        self.assertLess(p["volume"], 1.647)

    def test_borders_that_just_meet(self):
        # They have room or they do not, but the flat side is never open or folded over itself.
        for y in (1, -1):
            for h in (1, 2):
                for amt in (.4, .5):
                    d = run(f"p = box(6,6,.1) | cut([box(1,1,{h},at=(-1,{y},0)), box(1,1,{h},at=(1,{-y},0))]) | inset(top, {amt})\n")
                    if amt == .5 and not d["ok"]:
                        self.assertIn("no room for a border this wide", d["error"])
                        continue
                    p = d["parts"]["p"]
                    self.assertTrue(p["watertight"])
                    self.assertAlmostEqual(p["surface_area"], 71.2, places=9)

    def test_neck_narrower_than_two_borders(self):
        # An I with a web 1 wide.
        plate = "p = box(6,8,.1) | cut([box(3,4,1,at=(2,0,0)), box(3,4,1,at=(-2,0,0))]) | inset(top, %s)\n"
        d = run(plate % .4)
        self.assertTrue(d["parts"]["p"]["watertight"])
        self.assertAlmostEqual(d["parts"]["p"]["surface_area"], 59.8, places=9)
        for amt in (.6, .9):
            self.assertIn("no room for a border this wide", run(plate % amt).get("error", ""))


if __name__ == "__main__":
    unittest.main()
