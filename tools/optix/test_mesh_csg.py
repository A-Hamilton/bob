"""General CUDA Booleans compared with the original Bob expressions."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bob_scene
import boolean_model
import mesh_csg
import modeling

TORI = """
p = torus(18.5,5.4,segs=64,rings=32,rot=(7.1,-13.3,21.7),at=(-1.7,1.2,-.9))
    | OP(torus(16.7,4.6,segs=64,rings=32,rot=(67.3,11.9,-17.7),at=(1.31,-.86,1.43)))
"""
CHAIN = """
p=sphere(2) | add(sphere(1.6,at=(1,0,0))) | cut(cyl(.4,6,rot=(30,9,4))) | mat("aluminum")
"""


class MeshInputs(unittest.TestCase):
    def test_argument_checks_before_loading_cuda(self):
        t = np.ones((4, 3, 3))
        for a, b, op, d in (
            (t[0], t, "add", 0),
            (t, t[:3], "cut", 0),
            (t, t, "xor", 0),
            (t, t, "cut", -1),
        ):
            with self.assertRaises(ValueError):
                mesh_csg.generate(a, b, op, d)

    def test_chain_operands(self):
        name, steps, tag, rewritten, _, _ = boolean_model._plan(CHAIN)
        self.assertEqual(name, "p")
        self.assertEqual(steps[0], ("add", tag))
        self.assertEqual(steps[1][0], "cut")
        self.assertNotIn("| cut", rewritten)
        self.assertNotIn("| add", rewritten)
        self.assertIn("aluminum", rewritten)


@unittest.skipUnless(os.getenv("BOB_TEST_OPTIX") == "1", "requires CUDA")
class MeshDevice(unittest.TestCase):
    def compare(self, source):
        ref = bob_scene.read_scene(None, source=source)["parts"]["p"]
        scene, v, f, info = boolean_model.model(source, None, 0)
        self.assertEqual(info["method"], "mesh")
        for step in info.get("steps", [info]):
            self.assertEqual(step["preparation"], "CUDA")
            self.assertGreater(step["preparation_ms"], 0)
            self.assertEqual(step["assembly"], "CUDA")
            self.assertEqual(step["validation"], "CUDA")
            self.assertGreater(step["assembly_ms"], 0)
            self.assertGreater(step["validation_ms"], 0)
        self.assertEqual(info["triangles"], len(f))
        self.assertEqual(scene["mesh_names"], ["p"])
        # Check shared indices, orientation, every edge and every triangle.
        self.assertEqual(len(np.unique(f)), len(v))
        self.assertEqual(len(np.unique(v, axis=0)), len(v))
        edges = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
        directed = set(map(tuple, edges.tolist()))
        self.assertEqual(len(directed), len(edges))
        self.assertTrue(all((j, i) in directed for i, j in directed))
        a, b, c = v[f].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        self.assertTrue((np.sum(n * scene["normals"][::3], axis=1) > 0).all())
        np.testing.assert_allclose((a * n).sum() / 6, ref["volume"], rtol=2e-6)
        np.testing.assert_allclose(
            np.linalg.norm(n, axis=1).sum() / 2, ref["surface_area"], rtol=2e-6
        )
        np.testing.assert_allclose(v.min(axis=0), ref["bbox_min"], atol=3e-6, rtol=2e-6)
        np.testing.assert_allclose(v.max(axis=0), ref["bbox_max"], atol=3e-6, rtol=2e-6)
        return v, f, info

    def test_skew_tori_all_operations_and_stl(self):
        for op in ("add", "cut", "intersect"):
            with self.subTest(op=op):
                v, f, info = self.compare(TORI.replace("OP", op))
                self.assertGreater(info["crossings"], 0)
                self.assertEqual(info["operation"], op)
                self.assertFalse(info["contact_retry"])
                packed, reference = io.BytesIO(), io.BytesIO()
                mesh_csg.write_stl(packed, v, f)
                modeling._stl(reference, v, f)
                self.assertEqual(packed.getvalue(), reference.getvalue())

    def test_centered_and_rotated_cuts(self):
        for source in (
            "p=box(5) | add(cyl(1,7))",
            "p=box(5) | cut(cyl(1,7,axis=x))",
            "p=box(5) | cut(cone(1,2,7))",
            "p=sphere(2) | cut(sphere(2,at=(1,0,0)))",
            "p=cyl(2,8) | cut(cyl(1,8,axis=x))",
            "p=sphere(2) | cut(cyl(1,8))",
            "p=box(5) | cut(sphere(.45),at=[(-1,0,0),(1,0,0)])",
            "p=sphere(2) | intersect(sphere(1,at=(.25,0,0)))",
            "p=sphere(2) | add(sphere(.9,at=(3,0,0)))",
            "p=sphere(2) | cut(cyl(1,5,rot=(41,4,3))) | align_z0(0) | scale(.001)",
        ):
            with self.subTest(source=source):
                self.compare(source)

    def test_multiple_shells_and_repeated_crossings(self):
        source = """
p=cyl(.203,3,rot=(0,90,7.63),at=[(0,-.5,0),(0,.5,0)])
 | OP(cyl(.169,3,rot=(0,90,96.71),at=[(-.45,0,.125),(.45,0,.125)]))
"""
        for op in ("add", "cut", "intersect"):
            with self.subTest(op=op):
                _, _, info = self.compare(source.replace("OP", op))
                self.assertGreater(info["crossings"], 100)

    def test_chain(self):
        _, _, info = self.compare(CHAIN)
        self.assertEqual(info["operations"], ["add", "cut"])
        self.assertEqual(info["operation"], "add | cut")
        self.assertGreater(info["compute_ms"], 0)
        self.assertTrue(all(step["crossings"] for step in info["steps"]))

    def test_multiple_interior_holes_and_repeatability(self):
        # Both negatives sit entirely inside the same source triangle.
        source = "p=box(10,10,1) | cut(cyl(.3,3,segs=24,rot=(5,6,7)),at=[(2,0,0),(3,0,0)])"
        v, f, _ = self.compare(source)
        for _ in range(2):
            _, other_v, other_f, _ = boolean_model.model(source, None, 0)
            np.testing.assert_array_equal(v, other_v)
            np.testing.assert_array_equal(f, other_f)

    def test_disconnected_shells_with_an_interior_hole(self):
        # The first bore cuts the corner off the triangle containing the second bore.
        self.compare(
            "p=box(10,10,1) | cut(cyl(.86,3,segs=24,rot=(2,3,4)),at=[(-4.28,-4.28,0),(3,0,0)])"
        )

    def test_cooperative_triangulation(self):
        for segments, positions in ((520, "[(.016,0,0)]"), (2048, "[(.016,0,0),(.025,0,0)]")):
            with self.subTest(segments=segments):
                source = f"p=box(.08,.08,.008) | cut(cyl(.0024,.024,segs={segments},rot=(5,6,7)),at={positions})"
                v, f, info = self.compare(source)
                self.assertEqual(info["large_loops"], 2)
                _, other_v, other_f, _ = boolean_model.model(source, None, 0)
                np.testing.assert_array_equal(v, other_v)
                np.testing.assert_array_equal(f, other_f)

    def test_host_ring_limit_still_validates_on_cuda(self):
        # Two holes produce more than 9216 corners in each bridged cap.
        source = "p=box(.08,.08,.008) | cut(cyl(.0024,.024,segs=2400,rot=(5,6,7)),at=[(.016,0,0),(.025,0,0)])"
        scene, _, _, info = boolean_model.model(source, None, 0)
        self.assertEqual(info["preparation"], "CUDA")
        self.assertEqual(info["assembly"], "CPU")
        self.assertEqual(info["validation"], "CUDA")
        self.assertTrue(any("CPU assembly" in w for w in scene["warnings"]))

    def test_large_rings_still_reject_flipped_triangles(self):
        source = "p=box(10,10,1) | cut(cyl(.3,3,segs=2048,rot=(5,6,7)),at=[(2,0,0),(3,0,0)])"
        with self.assertRaisesRegex(RuntimeError, "flipped or collapsed"):
            boolean_model.model(source, None, 0)

    def test_detect_contacts_created_by_output_rounding(self):
        # Valid, disjoint double-precision cubes. At float32 precision
        # one pair shares a face and the other pair pinches at one corner.
        scene = bob_scene.read_scene(None, source="p=box(2)")
        t = scene["vertices"].reshape(-1, 3, 3).astype(np.float64)
        distance = 2.00000001
        with self.assertRaisesRegex(RuntimeError, "misoriented edge"):
            mesh_csg.generate(t, t + [distance, 0, 0], "add", 0)
        with self.assertRaisesRegex(RuntimeError, "non-manifold mesh vertex"):
            mesh_csg.generate(t, t + distance, "add", 0)
        v, f, info = mesh_csg.generate(t, t + 2.000001, "add", 0)
        self.assertEqual((len(v), len(f), info["validation"]), (16, 24, "CUDA"))

    def test_input_precision_and_invalid_topology(self):
        scene = bob_scene.read_scene(None, source="p=box(2)")
        t = scene["vertices"].reshape(-1, 3, 3).astype(np.float64)
        cracked = t.copy()
        cracked[0, 0, 0] += 1e-10  # Lost if the input weld uses float32.
        for bad in (cracked, np.concatenate([t, t + 2]), np.concatenate([t, t[:1, ::-1]])):
            with self.assertRaises(RuntimeError):
                mesh_csg.generate(bad, t + 10, "add", 0)

    def test_invalid_and_ambiguous_meshes(self):
        data = bob_scene.read_scene(None, source="p = sphere(1)")
        t = data["vertices"].reshape(-1, 3, 3)
        for bad in (t[:-1], t[:, ::-1], np.concatenate([t, t]), t * np.nan):
            with self.assertRaises(RuntimeError):
                mesh_csg.generate(bad, t + 1, "cut", 0)
        for other, op in ((t, "add"), (t + [2, 0, 0], "add"), (t + 3, "intersect")):
            with self.assertRaises(RuntimeError):
                mesh_csg.generate(t, other, op, 0)


@unittest.skipUnless(os.getenv("BOB_NATIVE_EXE"), "requires Windows GPU edition")
class MeshNative(unittest.TestCase):
    def test_moving_intersection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "joint.pipe"
            path.write_text(
                "p=sphere(2) | cut(cyl(.6,6,rot=(33,7,16),at=(.4*frame,0,0)))\n"
                "render(size=(128,96),spp=4,frames=3)",
                encoding="utf-8",
            )
            p = subprocess.run(
                [
                    os.environ["BOB_NATIVE_EXE"],
                    "render",
                    "--gpu",
                    "--gpu-model",
                    "--json",
                    "--out",
                    "joint.png",
                    path,
                ],
                cwd=tmp,
                check=False,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(p.returncode, 0, p.stdout)
            frames = json.loads(p.stdout)["frame_reports"]
            self.assertEqual(len(frames), 3)
            for frame in frames:
                info = frame["modeling"]
                self.assertEqual(info["method"], "mesh")
                self.assertEqual((info["assembly"], info["validation"]), ("CUDA", "CUDA"))
                self.assertGreater(info["crossings"], 0)
                self.assertEqual(info["device"], frame["device"])
            self.assertEqual(len({p.read_bytes() for p in Path(tmp).glob("joint_*.png")}), 3)
