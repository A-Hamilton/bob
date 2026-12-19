"""End-to-end coverage of Bob expressions, GPU selection and output safety."""

import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bob_scene
import curve_model

GEAR = """
h=10
_t = box(7,5,h,at=(26.5,0,0)) | bevel(vertical,.42,segs=3)
part = cyl(25,h,segs=128)
  | add(radial(_t,16))
  | cut(cyl(6,h+2,segs=96))
  | cut(cone(5.9,7.1,1.2,z0=h/2-.7,segs=96))
  | align_z0(0) | scale(.001) | mat("brass",round=.0003)
"""
TEE = """
n=96
b=10+frame
piece=cyl(12,72,segs=n,axis=x)
  | add(cyl(b,36,z0=0,segs=n))
  | cut(cyl(9,74,axis=x,segs=n))
  | cut(cyl(b-3,37,segs=n,z0=0))
  | align_z0(0) | scale(.001)
render(size=(144,96),spp=4)
"""


def read(source, **kwargs):
    kind, _, tag, script, keys, _ = curve_model.plan(source)
    log = []
    scene = bob_scene.read_scene(None, source=script, log=log, **kwargs)
    values = bob_scene.probe_values(log, tag)
    if set(values) != keys:
        raise ValueError("Missing parameters")
    return scene, curve_model.parameters(kind, values)


class CurvePlan(unittest.TestCase):
    def test_placement_and_material(self):
        scene, values = read(GEAR)
        self.assertEqual(scene["mesh_names"], ["part"])
        self.assertEqual(scene["materials"][0]["round"], 0.0003)
        self.assertEqual(values, [25, 10, 128, 16, 7, 5, 26.5, 0.42, 3, 6, 96, 5.9, 7.1, 1.2, 4.3])
        scene, values = read(TEE, frame=1, frames=2)
        self.assertEqual(scene["render"]["size"], [144, 96])
        self.assertEqual(values, [12, 72, 11, 36, 9, 8, 96])

    def test_decline_unsupported_shapes(self):
        for script in (
            GEAR + "print(volume(part))",
            GEAR + "print(volume(_t))",
            GEAR.replace("radial(_t,16)", "radial(_t,16,r=1)"),
            GEAR.replace("scale(.001)", "scale(.001,.001,.002)"),
            TEE.replace("z0=0", "z0=0,at=(1,2,3)"),
            TEE.replace("align_z0(0)", "rot(0,45,0)"),
            TEE.replace("cut(cyl(9", "add(cyl(9"),
            "def cyl(x)=box(x);" + TEE,
            TEE + "camera(at=bbox(piece)[1])",
        ):
            with self.subTest(script=script):
                self.assertIsNone(curve_model.plan(script))

    def test_reject_mismatched_profiles(self):
        for script in (
            TEE.replace("axis=x", "axis=y"),
            TEE.replace("9,74", "9,70"),
            TEE.replace("z0=0", "z0=.01"),
            TEE.replace("segs=n", "segs=64", 1),
            GEAR.replace("26.5,0", "26.5,1"),
            GEAR.replace("vertical", "top_rim"),
            GEAR.replace("h+2", "h-2"),
            GEAR.replace("segs=96", "segs=64", 1),
        ):
            with self.subTest(script=script), self.assertRaises(ValueError):
                read(script)


@unittest.skipUnless(os.getenv("BOB_TEST_OPTIX") == "1", "requires CUDA")
class CurveDevice(unittest.TestCase):
    def test_position_and_winding(self):
        for source in (GEAR, TEE):
            expected = bob_scene.read_scene(None, source=source)["parts"]
            name, part = next(iter(expected.items()))
            scene, v, f, info = curve_model.model(source, None, 0)
            self.assertEqual(scene["mesh_names"], [name])
            self.assertEqual(info["operations"], ["add", "cut", "cut"])
            self.assertEqual(info["triangles"], len(f))
            np.testing.assert_allclose(v.min(axis=0), part["bbox_min"], atol=1e-10)
            np.testing.assert_allclose(v.max(axis=0), part["bbox_max"], atol=1e-10)
            a, b, c = v[f].transpose(1, 0, 2)
            n = np.cross(b - a, c - a)
            np.testing.assert_allclose((a * n).sum() / 6, part["volume"], rtol=1e-8)
            self.assertTrue((np.sum(n * scene["normals"][::3], axis=1) > 0).all())


@unittest.skipUnless(os.getenv("BOB_NATIVE_EXE"), "requires Windows GPU edition")
class CurveCommand(unittest.TestCase):
    def test_export_and_rejection(self):
        exe = Path(os.environ["BOB_NATIVE_EXE"]).resolve()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "source.pipe"
            output = Path(d) / "model.stl"
            args = [exe, "eval", "--gpu", "--json", "--out", output, path]
            for kind, source in (("gear", GEAR), ("tee", TEE)):
                path.write_text(source, encoding="utf-8")
                p = subprocess.run(args, cwd=d, check=True, capture_output=True, timeout=90)
                report = json.loads(p.stdout)
                self.assertTrue(report["native"])
                self.assertEqual(report["modeling"]["operation"], kind)
                previous = output.read_bytes()
                self.assertEqual(struct.unpack_from("<I", previous, 80)[0], report["triangles"])
                self.assertEqual(len(previous), 84 + 50 * report["triangles"])
            path.write_text(TEE.replace("b=10", "b=15"), encoding="utf-8")
            p = subprocess.run(args, cwd=d, check=False, capture_output=True, timeout=90)
            self.assertEqual(p.returncode, 1)
            self.assertFalse(json.loads(p.stdout)["ok"])
            self.assertEqual(output.read_bytes(), previous)
