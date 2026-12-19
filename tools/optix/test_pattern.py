"""Bob pattern eligibility, geometry and optional CUDA parity tests."""

import os
import unittest
from unittest.mock import patch

import numpy as np

import bob_scene
import pattern


def reference(vertices, normals, transforms, device):
    rotations = transforms[:, :, :3].transpose(0, 2, 1)
    v = vertices @ rotations + transforms[:, None, :, 3]
    n = normals @ rotations
    return (v.reshape(-1, 3).astype("f"), n.reshape(-1, 3).astype("f"), {})


class PatternTests(unittest.TestCase):
    def test_not_a_terminal_operation(self):
        for source in (
            'msg="gear = box(1,1,1) | array(3)"',
            "def array(p,n)=p; g=box(1,1,1) | array(3)",
            "g=box(1,1,1) | array(3) | move(1,2,3)",
            "g=box(1,1,1) | cut(box(1,1,1) | array(3))",
            "g=box(1,1,1) | array(3); g=g | move(1,0,0)",
            "g=box(1,1,1) # | array(3)",
        ):
            with self.subTest(source=source):
                self.assertIsNone(pattern.model(source, None, 0))

    @patch("pattern.load_gpu", side_effect=AssertionError("unexpected GPU load"))
    def test_invalid_before_cuda(self, _load):
        for op in (
            "array(3,(1,0,0))",
            "array(2,(.9,0,0))",
            "radial(4,r=.5)",
            "radial(6)",
        ):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "Boolean"):
                pattern.model("shape=box(1,1,1) | " + op, None, 0)
        with self.assertRaisesRegex(ValueError, "256"):
            pattern.model("g=box(1,1,1) | array(257)", None, 0)
        with self.assertRaises(ValueError):
            pattern.model('g=box(1,1,1) | array("3",(2,0,0))', None, 0)
        with self.assertRaisesRegex(ValueError, "single"):
            pattern.model("a=box(1,1,1); b=box(1,1,1) | array(2,(0,0,2))", None, 0)

    @patch("pattern._expand", side_effect=reference)
    def test_settings_and_topology(self, _expand):
        script = """
_base=box(.02,.03,.04)
part = _base | mat("brass",round=.001)
       | array(n=5, step=(.1 + .1*frame,0,0)) # distance depends on time
render(size=128)
"""
        data, v, f, info = pattern.model(script, None, 0, frame=1, frames=3, export=True)
        self.assertEqual(info["operation"], "array")
        self.assertEqual(data["parts"]["part"]["components"], 5)
        self.assertEqual(data["parts"]["part"]["tris"], 60)
        self.assertEqual(data["materials"][0]["round"], 0.001)
        self.assertEqual(data["render"], {"size": [128, 128]})
        self.assertEqual(v.shape, (40, 3))
        self.assertEqual(f.shape, (60, 3))
        np.testing.assert_array_equal(v[f.ravel()], data["vertices"])
        np.testing.assert_allclose(v.max(axis=0), [0.81, 0.015, 0.02], atol=1e-7)
        edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]))
        self.assertTrue((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())

    @patch("pattern._expand", side_effect=reference)
    def test_pattern_probe_preserves_original_options(self, _expand):
        source = """
print("unrelated:n", 93)
piece = box(.02,.03,.04) | radial(n=3+frame, r=.2, axis="x")
render(size=64, fps=18)
"""
        with patch.object(bob_scene, "_evaluate", wraps=bob_scene._evaluate) as run:
            data, _, _, info = pattern.model(source, None, 0, frame=1, frames=3)
        run.assert_called_once()
        script = run.call_args.args[0]
        self.assertNotRegex(script, r"\b_(?:pattern|gpu)\w*\s*=")
        self.assertEqual(script.count("render("), 1)
        self.assertEqual(info["copies"], 4)
        self.assertEqual(data["render"], {"size": [64, 64], "fps": 18})
        self.assertIsNone(pattern.model("def print(a)=a; g=box(.1,.1,.1) | array(2)", None, 0))

    def compare(self):
        for op in (
            "array(5,(.1,-.2,0))",
            "array(2.5,(.1,0,0))",
            'radial(8,r=.12,axis="x")',
            "radial(8,r=.12,axis=y)",
            "radial(8,r=.12)",
        ):
            script = "p=box(.01,.02,.03,at=(.001,.002,.003)) | " + op
            with self.subTest(op=op):
                expected = bob_scene.read_scene(None, source=script)
                data, _, _, info = pattern.model(script, None, 0)
                self.assertEqual(info["triangles"], len(expected["ids"]))
                for field in ("vertices", "normals"):
                    np.testing.assert_allclose(data[field], expected[field], atol=1e-6)

    @patch("pattern._expand", side_effect=reference)
    def test_transforms_against_bob(self, _expand):
        self.compare()

    @unittest.skipUnless(os.environ.get("BOB_TEST_OPTIX") == "1", "requires CUDA")
    def test_gpu_against_bob(self):
        self.compare()
