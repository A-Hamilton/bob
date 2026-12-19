"""Compare the indexed CUDA junction with Bob's polygonal cylinder Booleans."""

import json
import os
import subprocess
import unittest

import numpy as np

from bob_command import bob_command
from curve import generate

TEE = [12, 72, 10, 36, 9, 7, 96]


def _reference(params):
    r, length, branch, height, inner, bore, n = params
    script = f"""
tee = cyl({r}, {length}, axis=x, segs={n})
  | add(cyl({branch}, {height}, segs={n}, z0=0))
  | cut(cyl({inner}, {length + 2}, axis=x, segs={n}))
  | cut(cyl({bore}, {height + 1}, segs={n}, z0=0))
"""
    proc = subprocess.run(
        [*bob_command(), "eval", "--json", "-"],
        input=script.encode(),
        capture_output=True,
        check=True,
        timeout=120,
    )
    return json.loads(proc.stdout)["parts"]["tee"]


class TeeInputs(unittest.TestCase):
    def test_bad_resolution(self):
        for n in (0, 3, 4.5, 30, 4100, float("inf")):
            with self.subTest(n=n), self.assertRaises(ValueError):
                generate("tee", [*TEE[:6], n], 0)


@unittest.skipUnless(os.getenv("BOB_TEST_OPTIX") == "1", "requires CUDA")
class TeeGPU(unittest.TestCase):
    def check_junction(self, params):
        reference = _reference(params)
        vertices, faces, info = generate("tee", params, 0)
        self.assertEqual(info["ordinal"], 0)
        self.assertGreater(info["compute_ms"], 0)
        self.assertEqual(info["triangles"], len(faces))
        self.assertEqual(vertices.dtype, np.float64)
        self.assertEqual(faces.dtype, np.uint32)
        self.assertEqual(len(np.unique(vertices, axis=0)), len(vertices))
        self.assertEqual(len(np.unique(faces)), len(vertices))
        np.testing.assert_allclose(vertices.min(axis=0), reference["bbox_min"], atol=1e-12)
        np.testing.assert_allclose(vertices.max(axis=0), reference["bbox_max"], atol=1e-12)

        # Each edge is used twice, once each way, with genus two for the
        # through-bore plus the connected vertical passage.
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        np.testing.assert_array_equal(counts, 2)
        self.assertEqual(len(np.unique(edges, axis=0)), len(edges))
        self.assertEqual(len(vertices) - len(counts) + len(faces), -2)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        self.assertTrue((lengths > 0).all())
        volume = float((a * normals).sum() / 6)
        self.assertGreater(volume, 0)
        np.testing.assert_allclose(volume, reference["volume"], rtol=1e-10)
        np.testing.assert_allclose(lengths.sum() / 2, reference["surface_area"], rtol=1e-10)
        return vertices, faces

    def test_fitting(self):
        points, faces = self.check_junction(TEE)
        # STL and GLB use float32 positions after alignment and mm conversion.
        aligned = ((points + [0, 0, TEE[0]]) * 0.001).astype(np.float32)
        a, b, c = aligned[faces].transpose(1, 0, 2)
        self.assertTrue((np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0).all())

    def test_section_events(self):
        # Coarse facets, branch smaller than the main bore, matching radii
        # across the two tubes, and a vertex coinciding with a section apex.
        for params in (
            [*TEE[:6], 4],
            [10, 40, 6, 15, 7, 4, 12],
            [10, 40, 6, 15, 6, 4, 64],
            [15, 50, 9, 20, 12, 6, 24],
            [*TEE[:6], 256],
        ):
            with self.subTest(params=params):
                self.check_junction(params)

    def test_invalid_dimensions(self):
        for i, value in ((0, 0), (1, 20), (2, 12), (3, 12), (4, 12), (5, 9)):
            params = TEE.copy()
            params[i] = value
            with self.subTest(params=params), self.assertRaises((ValueError, RuntimeError)):
                generate("tee", params, 0)
