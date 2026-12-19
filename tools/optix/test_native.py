"""Integration tests for in-process OptiX and the native Windows GPU edition."""

import ctypes as C
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import bob_gpu
from bob_scene import read_scene

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
NATIVE = os.environ.get("BOB_NATIVE_EXE")


@unittest.skipUnless(os.environ.get("BOB_TEST_OPTIX") == "1", "requires OptiX")
class SessionTests(unittest.TestCase):
    def test_reuse_resize_close_and_reopen(self):
        scene = read_scene(EXAMPLES / "rounded_edges.pipe")
        renderer = bob_gpu.load_renderer()
        handle = C.c_void_p()

        def render(width, denoise, ordinal=0):
            return bob_gpu.trace(scene, width, 80, 4, 4, denoise, ordinal, renderer, handle)

        try:
            first, info = render(96, False)
            self.assertTrue(handle.value)
            self.assertGreater(info["init_ms"], 0)
            with self.assertRaisesRegex((ValueError, RuntimeError), "device|session"):
                render(96, False, 1)
            self.assertTrue(handle.value)
            other, stats = render(128, True)
            self.assertEqual(other.shape, (80, 128, 4))
            self.assertEqual(stats["init_ms"], 0)
            self.assertGreater(stats["denoise_ms"], 0)
            again, _ = render(96, False)
            np.testing.assert_array_equal(first, again)
            for _ in range(2):
                self.assertEqual(renderer[2](C.byref(handle)), 0)
                self.assertFalse(handle.value)
            _, fresh = render(96, False)
            self.assertGreater(fresh["init_ms"], 0)
        finally:
            renderer[2](C.byref(handle))


@unittest.skipUnless(NATIVE, "set BOB_NATIVE_EXE to the installed Windows bob.exe")
class NativeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="bob tests ")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_bob(self, *args, ok=True):
        proc = subprocess.run(
            [str(Path(NATIVE).resolve()), *map(str, args)],
            cwd=self.root,
            capture_output=True,
            check=False,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0 if ok else 1, proc.stderr or proc.stdout)
        result = json.loads(proc.stdout)
        self.assertEqual(result["ok"], ok)
        if ok and "--gpu" in args:
            self.assertTrue(result["native"])
        return result

    def test_cpu_pass_through(self):
        path = self.root / "test file.pipe"
        path.write_text("p=box(1,2,3)", encoding="utf-8")
        self.assertEqual(self.run_bob("eval", "--json", path.name)["parts"]["p"]["volume"], 6)
        output = self.root / "absolute output.stl"
        self.run_bob("eval", "--json", "--out", output, path)
        self.assertEqual(output.stat().st_size, 84 + 50 * 12)
        self.run_bob("eval", "--json", ".\\" + path.name)

    def test_motion_and_encoders(self):
        for ext in ("gif", "y4m", "png"):
            path = self.root / ("output." + ext)
            result = self.run_bob(
                "render",
                "--gpu",
                "--json",
                "--frames",
                "4",
                "--fps",
                "20",
                "--size",
                "144x96",
                "--spp",
                "4",
                "--out",
                path,
                EXAMPLES / "animation.pipe",
            )
            frames = result["frame_reports"]
            self.assertEqual([x["frame"] for x in frames], list(range(4)))
            self.assertGreater(frames[0]["init_ms"], 0)
            self.assertFalse(any(x["init_ms"] for x in frames[1:]))
            if ext == "gif":
                with Image.open(path) as movie:
                    self.assertEqual(movie.n_frames, 4)
                    self.assertEqual(movie.info["duration"], 50)
                    images = []
                    for k in range(4):
                        movie.seek(k)
                        images.append(movie.convert("RGB").tobytes())
            elif ext == "png":
                self.assertFalse(path.exists())
                images = [(self.root / f"output_{k:04d}.png").read_bytes() for k in range(4)]
            else:
                header, payload = path.read_bytes().split(b"\n", 1)
                self.assertTrue(header.startswith(b"YUV4MPEG2 W144 H96 F20:1 "))
                stride = 144 * 96 * 3 // 2 + 6
                self.assertEqual(len(payload), 4 * stride)
                images = [payload[k * stride : (k + 1) * stride] for k in range(4)]
                self.assertTrue(all(frame.startswith(b"FRAME\n") for frame in images))
            self.assertEqual(len(set(images)), 4)

    def test_animated_cuda_geometry(self):
        script = self.root / "pattern.pipe"
        script.write_text(
            "p=box(.1,.1,.1) | radial(3+frame,r=.4)\n"
            "camera((0,-1,1),(0,0,0),fov=60)\n"
            "render(size=(128,96),spp=4,frames=3,fps=20)",
            encoding="utf-8",
        )
        path = self.root / "ring.gif"
        args = ("render", "--gpu", "--gpu-model", "--json", "--out", path, script)
        frames = self.run_bob(*args)["frame_reports"]
        self.assertEqual([f["modeling"]["copies"] for f in frames], [3, 4, 5])
        self.assertEqual([f["triangles"] for f in frames], [36, 48, 60])
        self.assertTrue(all(f["modeling"]["device"] == f["device"] for f in frames))
        self.assertTrue(all(f["modeling"]["operation"] == "radial" for f in frames))
        self.assertEqual([f["init_ms"] for f in frames[1:]], [0, 0])
        with Image.open(path) as movie:
            self.assertEqual(movie.n_frames, 3)
            images = []
            for k in range(3):
                movie.seek(k)
                images.append(movie.convert("RGB").tobytes())
            self.assertEqual(len(set(images)), 3)

        # A later frame that needs a Boolean must leave the previous movie intact.
        previous = path.read_bytes()
        script.write_text(
            "p=box(.1,.1,.1) | array(2,(.2-.15*frame,0,0))\nrender(size=(128,96),spp=4,frames=2)",
            encoding="utf-8",
        )
        self.assertIn("frame 1", self.run_bob(*args, ok=False)["error"])
        self.assertEqual(path.read_bytes(), previous)

    def test_gpu_mesh_formats(self):
        script = self.root / "shape.pipe"
        for op, expr in [
            ("terrain", "terrain(10,8,1,res=32,seed=2,falloff=.2)"),
            ("array", "box(.01,.02,.03) | array(4,(.1,0,0))"),
            ("radial", "box(.01,.02,.03) | radial(6,r=.2)"),
        ]:
            script.write_text("piece = " + expr, encoding="utf-8")
            for ext in ("glb", "obj", "stl"):
                output = self.root / (op + "." + ext)
                info = self.run_bob("eval", "--gpu", "--json", "--out", output, script)
                self.assertEqual(info["modeling"]["operation"], op)
                self.assertEqual(info["ordinal"], 0)
                self.assertGreater(info["modeling"]["compute_ms"], 0)
                n = info["triangles"]
                raw = output.read_bytes()
                if ext == "glb":
                    self.assertEqual(struct.unpack_from("<4sII", raw), (b"glTF", 2, len(raw)))
                    length = struct.unpack_from("<I", raw, 12)[0]
                    doc = json.loads(raw[20 : 20 + length])
                    self.assertEqual(doc["accessors"][2]["count"], 3 * n)
                elif ext == "stl":
                    self.assertEqual(len(raw), 84 + 50 * n)
                    self.assertEqual(struct.unpack_from("<I", raw, 80)[0], n)
                else:
                    self.assertEqual(raw.count(b"\nf "), n)
            info = self.run_bob(
                "render",
                "--gpu",
                "--gpu-model",
                "--json",
                "--out",
                self.root / "preview.png",
                "--size",
                "128x96",
                "--spp",
                "4",
                script,
            )
            self.assertEqual(info["modeling"]["operation"], op)
            self.assertEqual(info["triangles"], n)
            with Image.open(self.root / "preview.png") as img:
                self.assertGreater(np.asarray(img).std(), 1)

    def test_unsupported_mesh_keeps_original(self):
        output = self.root / "preserve.obj"
        output.write_bytes(b"prior")
        self.run_bob(
            "eval", "--gpu", "--json", "--out", output, EXAMPLES / "rounded_edges.pipe", ok=False
        )
        self.assertEqual(output.read_bytes(), b"prior")
