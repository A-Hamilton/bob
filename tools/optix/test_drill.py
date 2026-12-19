"""Grid bounds and optional end-to-end CUDA topology tests."""

import os
import unittest
from itertools import pairwise
from unittest.mock import patch

import numpy as np

import drill


def circle(n, radius):
    angle = np.arange(n) * (2 * np.pi / n)
    return radius * np.column_stack((np.cos(angle), np.sin(angle)))


def area(polygon):
    x, y = polygon.T
    return (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def perimeter(polygon):
    return np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1).sum()


RECT = np.array([[-45, -27], [45, -27], [45, 27], [-45, 27]], dtype=float)
# Four bevels, each with twelve segments, on a 90 x 54 plate.
ARC = np.linspace(0, np.pi / 2, 13)
ROUNDED = np.vstack(
    [
        corner + 4 * np.column_stack((np.cos(ARC + a), np.sin(ARC + a)))
        for corner, a in zip(((41, 23), (-41, 23), (-41, -23), (41, -23)), np.arange(4) * np.pi / 2)
    ]
)
CENTERS = np.array([[x, y] for y in (-18, 18) for x in range(-36, 37, 12)])
RING = circle(48, 3)


class DrillTests(unittest.TestCase):
    @patch("drill.load_gpu", side_effect=AssertionError("unexpected CUDA call"))
    def test_invalid_layout(self, _load):
        for outline, centers, ring, message in (
            (RECT[::-1], CENTERS, RING, "CCW"),
            (RECT, CENTERS, RING[::-1], "CCW"),
            (RECT, CENTERS, RING + 10, "origin"),
            (RECT, CENTERS[:-1], RING, "Cartesian"),
            (RECT, [[0, 0], [0, 0]], RING, "Cartesian"),
            (RECT, [[0, 0], [10, 0], [21, 0]], RING, "regular"),
            (RECT, [[0, 0], [6, 0]], RING, "touch"),
            (RECT, [[0, 24]], RING, "touch"),
            (ROUNDED, [[41.95, 23.95]], RING, "rounded corner"),
            (ROUNDED, [[41, 0], [44, 0]], circle(12, 0.2), "seam"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                drill.generate(outline, centers, ring, 0, 5, 0)
        with self.assertRaisesRegex(ValueError, "thickness"):
            drill.generate(RECT, CENTERS, RING, 5, 5, 0)

    def test_shared_seams(self):
        _, plan, sizes = drill._layout(ROUNDED, CENTERS[::-1], RING)
        nodes, holes, sides, loops, boundary = sizes
        self.assertEqual((nodes, holes, sides, loops, boundary), (72, 14, 48, 104, 66))
        # Boundary edges occur once and interior seams occur twice, oppositely.
        self.assertEqual(plan[holes], loops)
        cells = plan[holes + 1 : holes + 1 + loops]
        perimeter_ids = plan[-boundary:]
        edges = []
        for start, end in pairwise(plan[: holes + 1]):
            ids = cells[start:end]
            edges.extend(zip(ids, np.roll(ids, -1)))
        edges.extend(zip(np.roll(perimeter_ids, -1), perimeter_ids))
        self.assertEqual(len(edges), len(set(edges)))
        self.assertEqual(set(edges), {(b, a) for a, b in edges})

    @unittest.skipUnless(os.environ.get("BOB_TEST_OPTIX") == "1", "requires CUDA")
    def test_cuda_cut(self):
        for outline, centers, ring in (
            (ROUNDED, CENTERS[::-1], RING),
            (ROUNDED, [[0, 0]], circle(7, 4)),
            (ROUNDED, [[0, -14], [0, 14]], circle(3, 3)),
            (RECT, [[-10, 0], [10, 0]], RECT / 10),
        ):
            n = len(centers)
            with self.subTest(holes=n, sides=len(ring)):
                v, f, info = drill.generate(outline, centers, ring, -2, 3, 0)
                self.assertEqual(info["operation"], "cut")
                self.assertEqual(info["holes"], n)
                self.assertEqual(v.dtype, np.float64)
                self.assertEqual(f.dtype, np.uint32)
                edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
                unique = set(map(tuple, edges))
                self.assertEqual(len(unique), len(edges))
                self.assertEqual(unique, {(b, a) for a, b in unique})
                self.assertEqual(len(v) - len(edges) // 2 + len(f), 2 - 2 * n)
                a, b, c = v[f].transpose(1, 0, 2)
                normal = np.cross(b - a, c - a)
                areas = np.linalg.norm(normal, axis=1) / 2
                self.assertGreater(areas.min(), 0)
                cap = area(outline) - n * area(ring)
                volume = (a * normal).sum() / 6
                surface = 2 * cap + 5 * (perimeter(outline) + n * perimeter(ring))
                self.assertAlmostEqual(volume / (cap * 5), 1, places=11)
                self.assertAlmostEqual(areas.sum() / surface, 1, places=11)
