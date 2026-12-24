"""GLB scene instance tests. Run with BOB=/path/to/bob python3 bench/test_glb_instances.py."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from check_glb import check


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


class InstanceTests(unittest.TestCase):
    def export(self, source, scene=True):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scene.glb"
            args = [BOB, "eval", "--out", path, "-"]
            if scene:
                args.insert(2, "--scene")
            subprocess.run(args, input=source, text=True, capture_output=True, check=True)
            self.assertEqual(check(str(path))[0], [])
            raw = path.read_bytes()
        length = struct.unpack_from("<I", raw, 12)[0]
        return json.loads(raw[20:20 + length])

    def test_mesh_per_inst_call(self):
        doc = self.export("""
_part = box(1,2,3) | mat("steel")
inst(_part, at=[(0,0,0),(1,2,3)], rot=[(0,0,0),(0,0,90)], scale=[(1,1,1),(2,3,4)])
inst(_part | mat("aluminum"), at=[(8,0,0),(9,0,0)], name="other")
light("point", at=(2,3,4))
camera((3,-6,4), look=(0,0,0))
""")
        nodes = doc["nodes"]
        self.assertEqual([n["mesh"] for n in nodes if "mesh" in n], [0, 0, 1, 1])
        self.assertEqual([n["name"] for n in nodes[:4]], ["part_0", "part_1", "other_0", "other_1"])
        self.assertEqual(len(doc["meshes"]), 2)
        # Equal parts have the same normals and triangles, and each its own points, name and material.
        one, two = (m["primitives"][0] for m in doc["meshes"])
        self.assertEqual(len(doc["accessors"]), 4)
        self.assertEqual((one["indices"], one["attributes"]["NORMAL"]), (two["indices"], two["attributes"]["NORMAL"]))
        self.assertNotEqual(one["attributes"]["POSITION"], two["attributes"]["POSITION"])
        self.assertEqual((one["material"], two["material"]), (0, 1))
        self.assertEqual([m["name"] for m in doc["materials"]], ["steel", "aluminum"])
        self.assertEqual(nodes[1]["matrix"], [0,0,-2,0, 0,4,0,0, 3,0,0,0, 1,3,-2,1])
        self.assertEqual(doc["scenes"][0]["nodes"], list(range(len(nodes))))
        self.assertIn("camera", nodes[-1])

    def test_only_equal_parts_share(self):
        doc = self.export("""
a = cyl(1,2,segs=12)
b = cyl(1,2,segs=12, at=(5,0,0)) | mat("steel") | pivot((5,0,0))
turned = cyl(1,2,segs=12) | rot(ry=90)
larger = cyl(1.001,2,segs=12)
smooth = cyl(1,2,segs=12, at=(0,5,0)) | smooth(180)
""")
        of = {n["name"]: doc["meshes"][n["mesh"]]["primitives"][0] for n in doc["nodes"] if "mesh" in n}
        used = {k: (p["indices"], p["attributes"]["NORMAL"]) for k, p in of.items()}
        self.assertEqual(used["a"], used["b"])
        self.assertEqual(len(set(used.values())), len(used) - 1)
        self.assertEqual(len({p["attributes"]["POSITION"] for p in of.values()}), len(of))
        self.assertNotEqual(of["a"]["material"], of["b"]["material"])

    def test_deleted_and_replaced_parts(self):
        doc = self.export("""
_p = box(1,1,1)
inst(_p, at=[(i,0,0) for i in range(4)])
del("p_0")
p_2 = box(4,5,6)
""")
        nodes = [n for n in doc["nodes"] if "mesh" in n]
        self.assertEqual([n["name"] for n in nodes], ["p_1", "p_2", "p_3"])
        self.assertEqual([n["mesh"] for n in nodes], [0, 1, 0])
        self.assertNotIn("matrix", nodes[1])
        self.assertEqual(nodes[2]["matrix"][12:15], [3, 0, 0])

    def test_nonuniform_smooth_copy_keeps_its_own_normals(self):
        doc = self.export("""
_pin = cyl(1, 3, segs=16) | smooth(angle=35)
inst(_pin, at=[(0,0,0),(5,0,0),(10,0,0)], scale=[(1,1,1),(2,1,1),(2,2,2)])
""")
        nodes = [n for n in doc["nodes"] if "mesh" in n]
        self.assertEqual([n["mesh"] for n in nodes], [0, 1, 0])
        self.assertNotIn("matrix", nodes[1])

    def test_stretch_can_change_a_warped_quad_diagonal(self):
        doc = self.export("""
def hexp(r, a) = [(r*cos(2*pi*i/6 + a), r*sin(2*pi*i/6 + a)) for i in range(6)]
_p = loft([(0, hexp(1.4, 0)), (1.5, hexp(1.25, 0.26)), (3, hexp(1.1, 0.52))], segs=24)
inst(_p, at=[(0,0,0),(8,0,0),(16,0,0)], scale=[(1,1,1),(5,1,1),(1,1,1)])
""")
        nodes = [n for n in doc["nodes"] if "mesh" in n]
        self.assertEqual([n["mesh"] for n in nodes], [0, 1, 0])
        self.assertNotIn("matrix", nodes[1])

    def test_reused_name_preserves_unreplaced_siblings(self):
        doc = self.export("""
_p = box(1,1,1) | mat("steel")
inst(_p, at=[(i,0,0) for i in range(4)])
inst(_p | mat("aluminum"), at=[(0,5,0),(1,5,0)], name="p")
""")
        nodes = [n for n in doc["nodes"] if "mesh" in n]
        self.assertEqual([n["mesh"] for n in nodes], [0, 0, 1, 1])
        self.assertEqual([m["name"] for m in doc["materials"]], ["aluminum", "steel"])
        self.assertEqual([n["matrix"][14] for n in nodes], [-5, -5, 0, 0])

    def test_last_part_stays_baked(self):
        doc = self.export("_p = box(2,2,2)\ninst(_p, at=[(0,0,0),(4,5,6)])\n", scene=False)
        self.assertEqual(doc["nodes"][0], {"name": "p_1", "mesh": 0})
        self.assertEqual(doc["accessors"][0]["min"], [3, 5, -6])
        self.assertEqual(doc["accessors"][0]["max"], [5, 7, -4])


if __name__ == "__main__":
    unittest.main()
