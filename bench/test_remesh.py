"""Checks that distinguish a remesh from an unchanged, closed input."""
import json
import os
from pathlib import Path
import subprocess
import unittest
from tempfile import TemporaryDirectory

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


class Remesh(unittest.TestCase):
    def part(self, expression, *flags):
        r = subprocess.run([BOB, "eval", "--full", "--json", *flags, "-"],
                           input=f"p = {expression}\n", capture_output=True, text=True, timeout=15)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        p = json.loads(r.stdout)["parts"]["p"]
        self.assertTrue(p["watertight"])
        self.assertEqual(p["boundary_edges"], 0)
        self.assertEqual(p["non_manifold_edges"], 0)
        return p

    def test_resolution_and_default(self):
        p = self.part("sphere(1) | remesh(0.1)")
        self.assertEqual((p["faces"], p["verts"]), (1848, 1850))
        self.assertLess(abs(p["volume"] / self.part("sphere(1)")["volume"] - 1), 0.01)
        auto = self.part("box(1) | remesh()")
        self.assertEqual(auto, self.part("box(1) | remesh(voxel_size=0)"))
        self.assertEqual(auto["faces"], 6 * 16**2)
        self.assertEqual(self.part("box(1) | remesh(0.25)")["faces"], 6 * 4**2)

    def test_tiny_voxels_are_bounded(self):
        p = self.part("box(1,0.25,0.125) | remesh(0.00001)")
        self.assertEqual(p["faces"], 2 * (128 * 32 + 32 * 16 + 16 * 128))

    @unittest.skipUnless(os.environ.get("SCULTA"), "set SCULTA for the strict STL check")
    def test_rotated_frame_does_not_fold(self):
        # Edge counts alone miss self-intersections near the inside corners.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.stl"
            self.part("box(1.5) | cut(box(1.1,1.1,2)) | rot(-168.9,158.6,27.7) | remesh(0.12)",
                      "--out", path)
            r = subprocess.run([os.environ["SCULTA"], "eval", "--strict", "--json", "-"],
                               input=f'p = load("{path.as_posix()}")\n', capture_output=True,
                               text=True, timeout=15)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(json.loads(r.stdout)["parts"]["p"]["genus"], 1)

    def test_joined_shells(self):
        overlap = self.part("join(box(1), box(1, at=(0.5,0,0))) | remesh(0.05)")
        self.assertEqual((overlap["components"], overlap["genus"]), (1, 0))
        self.assertAlmostEqual(overlap["volume"], 1.5, delta=0.02)
        apart = self.part("join(box(1), box(1, at=(2,0,0))) | remesh(0.1)")
        self.assertEqual(apart["components"], 2)
        self.assertAlmostEqual(apart["volume"], 2, delta=0.02)

    def test_cavity_and_handle(self):
        cavity = self.part("box(1) | cut(box(0.5)) | remesh(0.1)")
        self.assertEqual(cavity["components"], 2)
        self.assertAlmostEqual(cavity["volume"], 0.875, delta=0.01)
        ring = self.part("torus(1,0.25) | remesh()")
        self.assertEqual((ring["components"], ring["genus"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
