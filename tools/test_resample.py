"""Run with python tools/test_resample.py /path/to/bob."""
import json
import subprocess
import sys
import unittest

BOB = sys.argv.pop(1) if len(sys.argv) > 1 else "bob"


def evaluate(source):
    proc = subprocess.run([BOB, "eval", "--full", "-"], input=source,
                          text=True, capture_output=True)
    return json.loads(proc.stdout)


class PathTests(unittest.TestCase):
    def points(self, expr):
        result = evaluate(f"print({expr})")
        self.assertTrue(result["ok"], result)
        return json.loads(result["log"][0])

    def test_open(self):
        self.assertEqual(self.points("resample([(0,0),(1,1),(2,0)],segs=4)"),
                         [[0, 0, 0], [.5, .625, 0], [1, 1, 0], [1.5, .625, 0], [2, 0, 0]])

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
