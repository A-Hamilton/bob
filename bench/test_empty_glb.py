"""GLB containers with no geometry still describe a valid scene."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_glb import check


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


class EmptyGlb(unittest.TestCase):
    def export(self, source, *flags):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.glb"
            subprocess.run([BOB, "eval", *flags, "--out", path, "-"], input=source,
                           text=True, capture_output=True, check=True, timeout=10)
            self.assertEqual(check(path)[0], [])
            raw = path.read_bytes()
        magic, version, length, json_length, kind = struct.unpack_from("<4sIII4s", raw)
        self.assertEqual((magic, version, length, kind), (b"glTF", 2, len(raw), b"JSON"))
        self.assertEqual(json_length % 4, 0)
        end = 20 + json_length
        return json.loads(raw[20:end]), raw[end:]

    def assert_geometry_absent(self, doc, tail):
        self.assertEqual(tail, b"")
        for key in ("meshes", "materials", "accessors", "bufferViews", "buffers"):
            self.assertNotIn(key, doc)

    def test_empty_scene_uses_only_a_json_chunk(self):
        for flags in ((), ("--scene",)):
            with self.subTest(flags=flags):
                doc, tail = self.export("print(1)", *flags)
                self.assert_geometry_absent(doc, tail)
                self.assertEqual(doc["scenes"][doc["scene"]], {})
                self.assertNotIn("nodes", doc)

    def test_camera_and_light_survive_without_a_mesh(self):
        doc, tail = self.export("""
camera((4,3,2),(0,0,0))
light("point",at=(2,3,4),power=12)
""", "--scene")
        self.assert_geometry_absent(doc, tail)
        roots = [doc["nodes"][i] for i in doc["scenes"][doc["scene"]]["nodes"]]
        light, camera = roots
        self.assertEqual(light["translation"], [2, 4, -3])
        self.assertEqual(camera["translation"], [4, 2, -3])
        index = light["extensions"]["KHR_lights_punctual"]["light"]
        self.assertEqual(doc["extensions"]["KHR_lights_punctual"]["lights"][index]["type"], "point")
        self.assertEqual(doc["cameras"][camera["camera"]]["type"], "perspective")

    def test_mesh_scene_still_has_a_nonempty_bin_chunk(self):
        doc, tail = self.export("part=box(2)", "--scene")
        length, kind = struct.unpack_from("<I4s", tail)
        self.assertEqual(kind, b"BIN\0")
        self.assertGreater(length, 0)
        self.assertEqual(length, len(tail) - 8)
        self.assertEqual(length, doc["buffers"][0]["byteLength"])
        self.assertEqual(doc["nodes"][0]["mesh"], 0)
        self.assertEqual(doc["nodes"][0]["name"], "part")


if __name__ == "__main__":
    unittest.main()
