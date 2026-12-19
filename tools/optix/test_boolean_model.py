"""Bob language, CPU reference and native integration for CUDA Booleans."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bob_scene
import boolean_model

PLATE = """
_row = array(cyl(2, 6, segs=32, at=(-8,0,0)), 3, (8,0,0))
plate = box(24, 16, 4)
    | bevel(vertical, 2, segs=4)
    | cut(_row, at=[(0,-4,0), (0,4,0)])
    | align_z0(0) | scale(.001)
    | mat("aluminum", round=.0003)
render(size=(128,96),spp=4)
"""


class BooleanReader(unittest.TestCase):
    def test_reject_unsafe_rewrites(self):
        for script in (
            "def cut(a,b)=a; p=box() | cut(box())",
            "p=box() | cut(box()) | cut(box())",
            "p=box() | cut(box()) | rot(0,0,90)",
            "p=box() | cut(box()) | mat(part=box())",
            "p=box() | cut(box()); print(volume(p))",
            "p=box() | cut(box()); camera(at=bbox(p)[1])",
            "p=box() | cut(box(), other=1)",
            "p=box() | cut(box()) + box()",
            "p=box() | cut(box()) | scale(1,2,3)",
            "p=box() | cut(box()) if frame else box()",
            "_p=box() | cut(cyl())",
        ):
            with self.subTest(script=script):
                self.assertIsNone(boolean_model._plan(script))

    def test_placement_and_material(self):
        name, op, tag, source, transforms, required = boolean_model._plan(PLATE)
        self.assertEqual((name, op, transforms), ("plate", "cut", ["align_z0", "scale"]))
        self.assertNotIn("| cut", source)
        log = []
        data = bob_scene.read_scene(None, source=source, log=log)
        values = bob_scene.probe_values(log, tag)
        self.assertEqual(set(values), required)
        np.testing.assert_array_equal(
            boolean_model._offsets(values),
            [[x, y, 0] for y in (-4, 4) for x in (0, 8, 16)],
        )
        self.assertEqual(data["materials"][0]["round"], 0.0003)
        self.assertEqual(data["render"]["size"], [128, 96])

    def test_unsupported_geometry_before_cuda(self):
        for script in (
            "p=box(5) | cut(cyl(1,1))",
            "p=box(5) | add(cyl(1,7))",
            "p=box(5) | cut(cyl(1,7,axis=x))",
            "p=box(5) | cut(cone(1,2,7))",
            "p=box(5) | cut(cyl(1,7),at=[(0,0,0),(0,0,0)])",
            "a=box(); p=box(5) | cut(box(1))",
            "p=box(5) | cut(box(1),at=(1,2,3,4,5))",
            "p=box(5) | cut(array(box(1),257,(1,0,0)))",
        ):
            with self.subTest(script=script), self.assertRaises(ValueError):
                boolean_model.model(script, None, 0)


@unittest.skipUnless(os.getenv("BOB_TEST_OPTIX") == "1", "requires CUDA")
class BooleanDevice(unittest.TestCase):
    def test_compare_with_stock_bob(self):
        for script in (
            PLATE,
            "p=box(8,6,3) | cut(box(2,2,5),at=[(-2,0,0),(2,0,0)])",
            "p=box(8,6,3) | add(box(2,2,5),at=(2,0,0))",
            "p=box(8,6,3) | intersect(box(2,2,5),at=(2,0,0))",
            "p=box(8,6,3) | cut(array(cyl(.5,5),2,(2,0)),at=[(-1,-1),(-1,1)],) | align_z0()",
        ):
            with self.subTest(script=script):
                reference = bob_scene.read_scene(None, source=script)["parts"]
                name, part = next(iter(reference.items()))
                scene, v, f, info = boolean_model.model(script, None, 0)
                self.assertEqual(scene["mesh_names"], [name])
                self.assertEqual(info["triangles"], len(f))
                self.assertTrue(info["device"])
                np.testing.assert_array_equal(scene["vertices"], v[f.ravel()].astype(np.float32))
                np.testing.assert_allclose(v.min(axis=0), part["bbox_min"], atol=1e-8)
                np.testing.assert_allclose(v.max(axis=0), part["bbox_max"], atol=1e-8)
                a, b, c = v[f].transpose(1, 0, 2)
                n = np.cross(b - a, c - a)
                np.testing.assert_allclose((a * n).sum() / 6, part["volume"], rtol=1e-6)
                np.testing.assert_allclose(
                    np.linalg.norm(n, axis=1).sum() / 2, part["surface_area"], rtol=1e-6
                )
                self.assertTrue((np.sum(n * scene["normals"][::3], axis=1) > 0).all())
                self.assertEqual(len(v) - len(f) // 2, 2 * (part["components"] - part["genus"]))


@unittest.skipUnless(os.getenv("BOB_NATIVE_EXE"), "requires Windows GPU edition")
class NativeBoolean(unittest.TestCase):
    def test_moving_cut_and_failed_export(self):
        exe = Path(os.environ["BOB_NATIVE_EXE"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "moving.pipe"
            path.write_text(
                "p=box(8,6,3) | cut(cyl(1,5),at=(frame,0,0))\nrender(size=(128,96),spp=4,frames=3)",
                encoding="utf-8",
            )
            result = subprocess.run(
                [exe, "render", "--gpu", "--gpu-model", "--json", "--out", "test.png", path],
                cwd=tmp,
                check=True,
                capture_output=True,
                timeout=120,
            )
            frames = json.loads(result.stdout)["frame_reports"]
            self.assertEqual([r["modeling"]["holes"] for r in frames], [1, 1, 1])
            self.assertTrue(all(r["device"] == r["modeling"]["device"] for r in frames))
            self.assertEqual(len({p.read_bytes() for p in Path(tmp).glob("test_*.png")}), 3)
            path.write_text("p=box(8) | cut(cyl(1,4))", encoding="utf-8")
            output = Path(tmp) / "old.stl"
            output.write_bytes(b"previous")
            result = subprocess.run(
                [exe, "eval", "--gpu", "--json", "--out", output, path],
                check=False,
                cwd=tmp,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("through-cut", json.loads(result.stdout)["error"])
            self.assertEqual(output.read_bytes(), b"previous")
