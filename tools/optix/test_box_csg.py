"""Exact endpoint, winding, manifold and volume tests for CUDA box CSG."""

import json
import os
import unittest

import numpy as np

import box_csg


def box(lo, hi):
    return np.array([[lo, hi]], dtype=np.float64)


BASE = box((0, 0, 0), (3, 3, 3))
TOOL = box((1, 1, -1), (2, 2, 4))


class BoxInputs(unittest.TestCase):
    def test_invalid_geometry(self):
        for invalid in (
            BASE[:0],
            BASE[0],
            BASE[:, ::-1],
            box((0, 0, 0), (1, 0, 2)),
            box((0, -np.inf, 0), (1, 1, 1)),
            box((0, 0, 0), (1, 1, np.nan)),
        ):
            with self.assertRaises(ValueError):
                box_csg.generate(invalid, TOOL, "cut", 0)
        with self.assertRaises(ValueError):
            box_csg.generate(BASE, TOOL, "xor", 0)
        with self.assertRaises(ValueError):
            box_csg.generate(BASE, TOOL, "add", -1)

    def test_grid_budget_before_allocation(self):
        corners = np.arange(200, dtype=float)[:, None] * np.ones(3)
        cubes = np.stack((corners, corners + 0.5), axis=1)
        with self.assertRaisesRegex(ValueError, "grid"):
            box_csg.generate(cubes, BASE, "add", 0)

    def test_compression_preserves_close_planes(self):
        high = np.nextafter(1.0, 2.0)
        cutter = box((1, 1, -1), (high, 2, 4))
        axes, dims, indices = box_csg._compress(BASE, cutter)
        self.assertEqual(dims, (3, 3, 3))
        np.testing.assert_array_equal(axes[0], [0, 1, high, 3])
        np.testing.assert_array_equal(indices[1, :, 0], [1, 2])


@unittest.skipUnless(os.getenv("BOB_TEST_OPTIX") == "1", "requires CUDA")
class BoxGpu(unittest.TestCase):
    def check_mesh(self, a, b, op, volume):
        vertices, faces, info = box_csg.generate(a, b, op, 0)
        self.assertEqual(vertices.dtype, np.float64)
        self.assertEqual(faces.dtype, np.uint32)
        self.assertEqual(info["operation"], op)
        self.assertEqual(info["ordinal"], 0)
        self.assertTrue(info["device"])
        self.assertGreater(info["compute_ms"], 0)
        self.assertEqual(info["triangles"], len(faces))
        json.dumps(info, allow_nan=False)
        for i in range(3):
            planes = np.concatenate((a[:, :, i], b[:, :, i]))
            self.assertTrue(np.isin(vertices[:, i], planes).all())
        # Check both manifoldness and consistent winding across every edge.
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        np.testing.assert_array_equal(counts, 2)
        self.assertEqual(len(np.unique(edges, axis=0)), len(edges))
        p, q, r = vertices[faces].transpose(1, 0, 2)
        normals = np.cross(q - p, r - p)
        np.testing.assert_array_equal(np.count_nonzero(normals, axis=1), 1)
        self.assertAlmostEqual(float((p * normals).sum() / 6), volume, places=10)
        return vertices

    def test_all_operations(self):
        for op, volume in (("cut", 24), ("intersect", 3), ("add", 29)):
            with self.subTest(op=op):
                self.check_mesh(BASE, TOOL, op, volume)

    def test_overlapping_operands_and_closed_cavity(self):
        a = np.concatenate((BASE, box((1, 0, 0), (4, 3, 3))))
        b = np.concatenate((box((1, 1, 1), (2, 2, 2)), box((1.25, 1, 1), (3, 2, 2))))
        self.check_mesh(a, b, "cut", 34)

    def test_coplanar_join_and_small_features(self):
        self.check_mesh(BASE, box((3, 0, 0), (4, 3, 3)), "add", 36)
        high = 1 + 2**-35
        points = self.check_mesh(BASE, box((1, 1, -1), (high, 2, 4)), "cut", 27 - 3 * (high - 1))
        self.assertIn(high, points[:, 0])

    def test_many_cutters(self):
        cutters = np.array(
            [
                [(x + 0.25, y + 0.25, -1), (x + 0.75, y + 0.75, 2)]
                for x in range(16)
                for y in range(12)
            ]
        )
        self.check_mesh(box((0, 0, 0), (16, 12, 1)), cutters, "cut", 16 * 12 * 0.75)

    def test_failures(self):
        for op, other, reason in (
            ("add", box((3, 3, 3), (4, 4, 4)), "Non-manifold"),
            ("add", box((3, 3, 1), (4, 4, 2)), "Non-manifold"),
            ("cut", box((3, 1, 1), (4, 2, 2)), "Tangent"),
            ("cut", BASE, "Empty"),
            ("intersect", box((4, 4, 4), (5, 5, 5)), "Empty"),
        ):
            with self.subTest(op=op, reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                box_csg.generate(BASE, other, op, 0)
