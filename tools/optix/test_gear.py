"""Compare the CUDA radial gear union and countersink with Bob's solid model."""

import os
import unittest

import numpy as np

from bob_scene import read_scene
from curve import generate

GEAR = [25, 10, 128, 16, 7, 5, 26.5, 0.42, 3, 6, 96, 5.9, 7.1, 1.2, 4.3]


def _bob(values):
    r, h, res, n, w, d, x, b, k, bore, c, lo, hi, z, at = values
    source = f"""
_tooth = box({w}, {d}, {h}, at=({x}, 0, 0)) | bevel(vertical, {b}, segs={k})
gear = cyl({r}, {h}, segs={res})
    | add(radial(_tooth, {n}))
    | cut(cyl({bore}, {h + 2}, segs={c}))
    | cut(cone({lo}, {hi}, {z}, segs={c}, z0={at}))
"""
    return read_scene(None, source=source)["parts"]["gear"]


class GearTests(unittest.TestCase):
    def test_invalid_resolution(self):
        for index, value in ((2, 0), (3, 257), (8, 1.5), (10, 4097)):
            args = GEAR.copy()
            args[index] = value
            with self.assertRaises(ValueError):
                generate("gear", args, 0)

    @unittest.skipUnless(os.environ.get("BOB_TEST_OPTIX") == "1", "requires CUDA")
    def test_unsupported_cuts(self):
        for index, value in ((3, 36), (6, 30), (7, 2.6), (11, 6.5), (14, 4.99)):
            args = GEAR.copy()
            args[index] = value
            with (
                self.subTest(index=index),
                self.assertRaises((ValueError, RuntimeError)),
            ):
                generate("gear", args, 0)

    @unittest.skipUnless(os.environ.get("BOB_TEST_OPTIX") == "1", "requires CUDA")
    def test_bob_parity(self):
        for args in (
            GEAR,
            # The root, tooth and bore phases need not be aligned.
            [28, 8, 139, 20, 8, 4.5, 30, 0.5, 4, 8, 83, 7.5, 9.5, 2, 2.8],
            [25, 14, 96, 12, 7, 5, 26.5, 0.4, 1, 5, 96, 4.8, 6.2, 1, 6.4],
            [25, 14, 129, 16, 7, 5, 26.5, 0.4, 5, 5, 73, 4.8, 6.2, 1, 6.4],
        ):
            with self.subTest(segments=args[2]):
                expected = _bob(args)
                v, f, info = generate("gear", args, 0)
                self.assertEqual(info["triangles"], len(f))
                self.assertEqual(info["operation"], "gear")
                self.assertEqual(v.dtype, np.float64)
                self.assertEqual(f.dtype, np.uint32)
                self.assertEqual(len(np.unique(v, axis=0)), len(v))
                np.testing.assert_allclose(v.min(axis=0), expected["bbox_min"], atol=1e-10)
                np.testing.assert_allclose(v.max(axis=0), expected["bbox_max"], atol=1e-10)

                # Opposite edge pairs and Euler characteristic zero for the bore.
                edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
                unique = set(map(tuple, edges))
                self.assertEqual(len(unique), len(edges))
                self.assertEqual(unique, {(b, a) for a, b in unique})
                self.assertEqual(len(v) - len(edges) // 2 + len(f), 0)
                a, b, c = v[f].transpose(1, 0, 2)
                normals = np.cross(b - a, c - a)
                areas = np.linalg.norm(normals, axis=1) / 2
                self.assertGreater(areas.min(), 0)
                self.assertAlmostEqual(areas.sum() / expected["surface_area"], 1, places=10)
                volume = (a * normals).sum() / 6
                self.assertAlmostEqual(volume / expected["volume"], 1, places=10)
