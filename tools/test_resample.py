"""Run with python tools/test_resample.py /path/to/bob."""
import json
import os
import subprocess
import sys
import unittest

BOB = sys.argv.pop(1) if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]) else os.environ.get("BOB", "bob")


def evaluate(source):
    proc = subprocess.run([BOB, "eval", "--full", "-"], input=source,
                          text=True, capture_output=True)
    return json.loads(proc.stdout)


class PathTests(unittest.TestCase):
    def points(self, expr):
        result = evaluate(f"print({expr})")
        self.assertTrue(result["ok"], result)
        return json.loads(result["log"][0])

    def near(self, got, want):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            for a, b in zip(g, w):
                self.assertAlmostEqual(a, b, places=12)

    def test_open(self):
        self.near(self.points("resample([(0,0),(1,1),(2,0)],segs=4)"),
                  [[0, 0, 0], [.5, .625, 0], [1, 1, 0], [1.5, .625, 0], [2, 0, 0]])

    def test_same_curve_as_spline(self):
        self.near(self.points("resample([(0,0),(1,3),(2,0),(4,1)],segs=6)"),
                  self.points("spline([(0,0),(1,3),(2,0),(4,1)],n=2)"))

    def test_repeat_does_not_overshoot(self):
        for p in self.points("resample([(0,0),(0,0),(1,0),(1,0),(1,0)],segs=12)"):
            self.assertTrue(-1e-9 <= p[0] <= 1 + 1e-9, p)

    def test_linear_smooth(self):
        self.assertEqual(self.points("resample([(0,0),(1,1),(2,0)],4,cubic=false,smooth=1)"),
                         [[0, 0, 0], [.5, .24, 0], [1, .48, 0], [1.5, .24, 0], [2, 0, 0]])

    def test_repeated_points(self):
        self.assertEqual(self.points("resample([(0,0,2),(0,0,2),(0,0,2)],3)"), [[0, 0, 2]] * 4)

    def test_segment_count(self):
        path = self.points("resample([(0,0,1),(1,2,2),(3,4,5)],7)")
        self.assertEqual(len(path), 8)
        self.assertEqual(path[0], [0, 0, 1])
        # The cubic is evaluated at t=1 too, so the endpoint can differ by roundoff.
        for actual, expected in zip(path[-1], [3, 4, 5]):
            self.assertAlmostEqual(actual, expected, places=14)

    def test_bad_inputs(self):
        for args in ["[(1,1)]", "[(0,0),(1,1)],smooth=-1", "[(0,0),(1,1)],smooth=2"]:
            self.assertFalse(evaluate(f"print(resample({args}))")["ok"])

    def test_tube(self):
        result = evaluate("a = tube(resample([(0,0,0),(0,0,1),(1,0,2)],18),0.05)")
        self.assertTrue(result["parts"]["a"]["watertight"], result)


if __name__ == "__main__":
    unittest.main()
