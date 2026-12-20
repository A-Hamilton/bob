"""Closed sweeps need three distinct path points after cleaning."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


def eval_sweep(out, path, closed, radius):
    profile = [(-radius, -radius), (radius, -radius), (radius, radius), (-radius, radius)]
    return subprocess.run(
        [BOB, "eval", "--full", "--json", "--out", out, "-"],
        input=f"part=sweep({profile},{path},closed={'true' if closed else 'false'})\n",
        text=True, capture_output=True, timeout=10,
    )


class ClosedSweep(unittest.TestCase):
    def test_rejects_degenerate_closed_paths_before_writing(self):
        a, b = (0, 0, 0), (0, 0, 5)
        for path in ([a, b], [a, b, a], [a, a, b, b, a], [a, b, a, b], [a, b, (0, 0, 5 + 5e-13)]):
            with self.subTest(path=path), TemporaryDirectory() as directory:
                target = Path(directory) / "part.stl"
                # Preserve an existing file, even when the command was explicitly asked to write it.
                target.write_bytes(b"previous output")
                result = eval_sweep(target, path, True, 1)
                self.assertNotEqual(result.returncode, 0)
                report = json.loads(result.stdout)
                self.assertFalse(report["ok"])
                self.assertIn("closed path of 3 or more distinct points", report["error"])
                self.assertEqual(target.read_bytes(), b"previous output")

    def assert_export(self, path, closed, radius, volume, genus):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "part.stl"
            result = eval_sweep(target, path, closed, radius)
            self.assertEqual(result.returncode, 0, result.stderr)
            part = json.loads(result.stdout)["parts"]["part"]
            self.assertEqual((part["watertight"], part["components"], part["genus"]), (True, 1, genus))
            self.assertAlmostEqual(part["volume"], volume, delta=volume * 1e-8)
            raw = target.read_bytes()
            count, = struct.unpack_from("<I", raw, 80)
            self.assertGreater(count, 0)
            self.assertEqual(len(raw), 84 + 50 * count)
            edges, triples = Counter(), []
            for offset in range(96, len(raw), 50):
                xyz = struct.unpack_from("<9f", raw, offset)
                a, b, c = (xyz[i:i + 3] for i in (0, 3, 6))
                edges.update(((a, b), (b, c), (c, a)))
                triples.append(a[0] * (b[1] * c[2] - b[2] * c[1])
                               + a[1] * (b[2] * c[0] - b[0] * c[2])
                               + a[2] * (b[0] * c[1] - b[1] * c[0]))
            self.assertTrue(all(a != b and n == edges[b, a] == 1 for (a, b), n in edges.items()))
            self.assertAlmostEqual(math.fsum(triples) / 6, volume, delta=volume * 2e-6)
            return raw

    def test_open_two_point_sweep_remains_valid(self):
        self.assert_export([(0, 0, 0), (0, 0, 5)], False, 1, 20, 0)

    def test_three_distinct_points_form_a_valid_closed_sweep(self):
        a, b, c = (0, 0, 0), (4, 0, 0), (0, 3, 0)
        normal = self.assert_export([a, b, c], True, 0.1, 0.48, 1)
        repeated = self.assert_export([a, a, b, c, c, a], True, 0.1, 0.48, 1)
        self.assertEqual(repeated, normal)


if __name__ == "__main__":
    unittest.main()
