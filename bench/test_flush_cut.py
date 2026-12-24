"""Holes whose tools end flush with a part of many faces go through, without a thin lid."""
import json
import math
import os
from pathlib import Path
import subprocess
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


class FlushCut(unittest.TestCase):
    def check(self, source, genus, volume):
        r = subprocess.run([BOB, "eval", "--json", "--full", "-"], input=source, text=True, capture_output=True, timeout=60)
        p = json.loads(r.stdout)["parts"]["d"]
        self.assertTrue(p["watertight"])
        self.assertEqual((p["components"], p["genus"]), (1, genus))
        self.assertAlmostEqual(p["volume"], volume, places=9)

    def test_many_holes(self):
        # 1.2.1: genus 32 of 60.
        disc = "_c = cyl(1, 0.2, segs=4096)\nd = _c | cut([box(0.02, 0.02, %s, at=(0.9*cos(i*0.1), 0.9*sin(i*0.1), %s)) for i in range(60)])\n"
        full = 0.1 * 4096 * math.sin(2 * math.pi / 4096)
        for height, z in ((0.2, 0), (0.3, 0.05), (0.3, -0.05), (0.3, 0)):
            with self.subTest(height=height, z=z):
                self.check(disc % (height, z), 60, full - 60 * 0.02 * 0.02 * 0.2)

    def test_flush_pocket_and_joined_block(self):
        full = 0.1 * 4096 * math.sin(2 * math.pi / 4096)
        base = "_c = cyl(1, 0.2, segs=4096) | cut(box(0.1, 0.1, 1, at=(0.5, 0.1, 0)))\n"
        self.check(base + "d = _c | cut([box(0.1, 0.1, 0.1, at=(-0.5, 0.2*i - 0.4, 0.05)) for i in range(5)])\n", 1, full - 0.002 - 0.005)
        self.check(base + "d = _c | add(box(0.1, 0.1, 0.1, at=(-0.5, 0.1, 0.15)))\n", 1, full - 0.002 + 0.001)


if __name__ == "__main__":
    unittest.main()
