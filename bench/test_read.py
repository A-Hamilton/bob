"""Files that load(), inspect and convert read: GLB, glTF, 3MF, PLY and OFF, made here with the standard library."""
import base64
import io
import json
import os
from pathlib import Path
import random
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zipfile

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()

# A block of 1 x 2 x 3 with a corner at the origin, seen from outside.
CORNERS = [(x, y, z) for x in (0, 1) for y in (0, 2) for z in (0, 3)]
QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
TRIANGLES = [t for a, b, c, d in QUADS for t in ((a, b, c), (a, c, d))]


def gltf(nodes, positions=CORNERS, indices=TRIANGLES, scene=(0,), mode=4, **more):
    flat = [i for t in indices for i in t]
    data = b"".join(struct.pack("<3f", *p) for p in positions) + struct.pack(f"<{len(flat)}H", *flat)
    split = 12 * len(positions)
    look = {"name": "red \"one\"", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1], "metallicFactor": 0.25}}
    return {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(scene)}], "nodes": nodes,
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0, "mode": mode}]}],
            "materials": [look], "buffers": [{"byteLength": len(data)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3"},
                          {"bufferView": 1, "componentType": 5123, "count": len(flat), "type": "SCALAR"}],
            "bufferViews": [{"buffer": 0, "byteLength": split}, {"buffer": 0, "byteOffset": split, "byteLength": len(data) - split}],
            **more}, data


def glb(doc, data):
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    data += b"\0" * (-len(data) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(data), b"BIN\0") + data)


def three_mf(objects, items, unit="millimeter", **files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("3D/3dmodel.model", f'<?xml version="1.0"?><!-- <object id="7"> --><model unit="{unit}"><resources>{objects}'
                                       f'</resources><build>{items}</build></model>')
        for name, text in files.items():
            z.writestr(f"3D/{name}.model", text)
    return out.getvalue()


MESH = ("<mesh><vertices>" + "".join('<vertex x="%d" y="%d" z="%d"/>' % p for p in CORNERS) + "</vertices><triangles>"
        + "".join("<triangle v1='%d' v2='%d' v3='%d'/>" % t for t in TRIANGLES) + "</triangles></mesh>")


class Read(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)

    def bob(self, *args, script=None):
        return subprocess.run([BOB, *args], input=script, text=True, capture_output=True, timeout=60)

    def inspect(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        run = self.bob("inspect", "--json", path)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)["parts"]

    def check(self, part, lo, hi, volume, delta=1e-5):
        self.assertTrue(part["watertight"])
        self.assertAlmostEqual(part["volume"], volume, delta=delta)
        for a, b in zip(part["bbox_min"] + part["bbox_max"], (*lo, *hi)):
            self.assertAlmostEqual(a, b, delta=delta)

    def test_glb_nodes(self):
        turn = {"rotation": [0, 0, 0.5 ** 0.5, 0.5 ** 0.5]}
        doc, data = gltf([{"name": "top", "mesh": 0, "translation": [10, 0, 0], "children": [1]},
                          {"name": "top", "mesh": 0, "scale": [2, 2, 2], **turn},
                          {"mesh": 0, "matrix": [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 5, 1]}, {"name": "not shown", "mesh": 0}], scene=(0, 2))
        parts = self.inspect("a.glb", glb(doc, data))
        self.assertEqual(len(parts), 3)
        a, c, b = parts.values()
        # Y is up in the file: (x, y, z) becomes (x, -z, y).
        self.check(a, (10, -3, 0), (11, 0, 2), 6)
        self.check(b, (6, -6, 0), (10, 0, 2), 48)
        self.check(c, (-1, -8, 0), (0, -5, 2), 6)
        self.assertEqual(a["material"], 'red "one"')

    def test_gltf_with_its_data_beside_it_or_in_it(self):
        doc, data = gltf([{"name": "caf\u00e9", "mesh": 0}])
        (self.dir / "x.bin").write_bytes(data)
        for uri in ("x.bin", "data:application/octet-stream;base64," + base64.b64encode(data).decode()):
            doc["buffers"][0]["uri"] = uri
            parts = self.inspect("a.gltf", json.dumps(doc).encode())
            self.check(parts["caf\u00e9"], (0, -3, 0), (1, 0, 2), 6)
        for uri, message in (("/dev/zero", "not beside it"), ("../x.bin", "not beside it"), ("C:x.bin", "not beside it"), ("a\\\\x.bin", "not beside it"), ("gone.bin", "gone.bin")):
            doc["buffers"][0]["uri"] = uri
            (self.dir / "b.gltf").write_text(json.dumps(doc))
            run = self.bob("inspect", self.dir / "b.gltf")
            self.assertEqual(run.returncode, 1)
            self.assertIn(message, run.stderr)

    def test_glb_strips_fans_and_plain_corners(self):
        # A tetrahedron as a strip: 0 1 2 3 0 1.
        spots = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1)]
        doc, data = gltf([{"mesh": 0}], spots, [(0, 1, 2), (3, 0, 1)], mode=5)
        part, = self.inspect("a.glb", glb(doc, data)).values()
        self.assertEqual((part["watertight"], part["tris"], round(part["volume"], 6)), (True, 4, 0.166667))
        doc, data = gltf([{"mesh": 0}], [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1), (2, 3)], mode=6)
        part, = self.inspect("a.glb", glb(doc, data)).values()
        self.assertEqual((part["tris"], part["surface_area"]), (2, 1))
        doc, data = gltf([{"mesh": 0}], [CORNERS[i] for t in TRIANGLES for i in t], [])
        del doc["meshes"][0]["primitives"][0]["indices"]
        part, = self.inspect("a.glb", glb(doc, data)).values()
        self.check(part, (0, -3, 0), (1, 0, 2), 6)
        self.assertEqual(part["verts"], 8)

    def test_our_own_glb_comes_back(self):
        path = self.dir / "a.glb"
        run = self.bob("eval", "--scene", "--full", "--out", path, "-",
                       script='a = box(2,3,4) | cut(cyl(r=0.5,h=9)) | color(1,0,0); b = torus(3,1,at=(9,0,1))')
        self.assertEqual(run.returncode, 0, run.stderr)
        want = json.loads(run.stdout)["parts"]
        for name, part in self.inspect("b.glb", path.read_bytes()).items():
            self.check(part, want[name]["bbox_min"], want[name]["bbox_max"], want[name]["volume"], 1e-3)

    def test_load(self):
        doc, data = gltf([{"name": "one", "mesh": 0}, {"name": "two", "mesh": 0, "translation": [5, 0, 0]}], scene=(0, 1))
        path = self.dir / "a.glb"
        path.write_bytes(glb(doc, data))
        run = self.bob("eval", "--json", "-", script=f'all = load("{path}"); one = load("{path}", part="two") | color(0,1,0)')
        parts = json.loads(run.stdout)["parts"]
        self.check(parts["all"], (0, -3, 0), (6, 0, 2), 12)
        self.check(parts["one"], (5, -3, 0), (6, 0, 2), 6)
        run = self.bob("eval", "-", script=f'x = load("{path}", part="six")')
        self.assertIn("no part 'six', only one two", run.stderr)
        run = self.bob("eval", "--json", "-", script=f'load("{path}", parts=true, to="mm")')
        self.check(json.loads(run.stdout)["parts"]["two"], (5000, -3000, 0), (6000, 0, 2000), 6e9, 1)

    def test_3mf(self):
        inner = f'<model><resources><object id="1" name="in &lt;&amp;&gt;">{MESH}</object></resources></model>'
        parts = self.inspect("a.3mf", three_mf(
            '<basematerials id="5"><base name="x" displaycolor="#000000"/><base name="blue" displaycolor="#0000FFFF"/></basematerials>'
            f'<object id="1" name="block" pid="5" pindex="1">{MESH}</object>'
            '<object id="2"><components><component objectid="1" transform="0 1 0 -1 0 0 0 0 1 10 0 0"/>'
            '<component objectid="1" p:path="/3D/other.model"/></components></object>',
            '<item objectid="1"/><item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 7"/>', other=inner))
        self.assertEqual(list(parts), ["block", "block_1", "in <&>"])
        self.check(parts["block"], (0, 0, 0), (1, 2, 3), 6)
        self.assertEqual(parts["block"]["material"], "blue")
        self.check(parts["block_1"], (8, 0, 7), (10, 1, 10), 6)
        self.check(parts["in <&>"], (0, 0, 7), (1, 2, 10), 6)

    def test_ply(self):
        head = ("ply\nformat {} 1.0\ncomment made by hand\nelement vertex 8\nproperty float x\nproperty double y\nproperty short z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 6\nproperty uchar flag\n"
                "property list uchar int vertex_indices\nelement edge 1\nproperty int a\nend_header\n")
        text = "".join("%d %d %d 255 0 0\n" % p for p in CORNERS) + "".join("9 4 %d %d %d %d\n" % q for q in QUADS) + "3\n"
        files = [head.format("ascii").encode() + text.encode()]
        for name, end in (("little", "<"), ("big", ">")):
            files.append(head.format(f"binary_{name}_endian").encode()
                         + b"".join(struct.pack(end + "fdh3B", *p, 255, 0, 0) for p in CORNERS)
                         + b"".join(struct.pack(end + "BB4i", 9, 4, *q) for q in QUADS) + struct.pack(end + "i", 3))
        for data in files:
            part = self.inspect("a.ply", data)[str(self.dir / "a.ply")]
            self.check(part, (0, 0, 0), (1, 2, 3), 6)
            self.assertEqual(part["faces"], 6)

    def test_off(self):
        rows = ["%d %d %d" % p for p in CORNERS] + ["4 %d %d %d %d 255 0 0  # red" % q for q in QUADS]
        for head in ("OFF\n# a note\n8 6 0\n", "OFF 8 6 12\n\n"):
            part = self.inspect("a.off", (head + "\n".join(rows)).encode())[str(self.dir / "a.off")]
            self.check(part, (0, 0, 0), (1, 2, 3), 6)

    def test_convert(self):
        doc, data = gltf([{"name": "one", "mesh": 0}, {"name": "two", "mesh": 0, "translation": [5, 0, 0]}], scene=(0, 1))
        (self.dir / "a.glb").write_bytes(glb(doc, data))
        for to, size in (("3mf", 1000), ("ply", 1), ("off", 1), ("stl", 1), ("obj", 1), ("glb", 1)):
            run = self.bob("convert", self.dir / "a.glb", self.dir / f"b.{to}")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("parts=2", run.stdout)
            parts = json.loads(self.bob("inspect", "--json", self.dir / f"b.{to}").stdout)["parts"]
            self.assertEqual(len(parts), 2 if to in ("3mf", "glb") else 1)
            self.assertAlmostEqual(sum(p["volume"] for p in parts.values()) / size ** 3, 12, places=4)
        run = self.bob("convert", self.dir / "b.stl", self.dir / "c.3mf", "--from", "in", "--to", "cm")
        self.assertEqual(run.returncode, 0, run.stderr)
        part, = json.loads(self.bob("inspect", "--json", self.dir / "c.3mf").stdout)["parts"].values()
        self.assertAlmostEqual(part["volume"], 12 * 25.4 ** 3, places=1)
        # Through a GLB, which is in metres, and back.
        for name in ("d.glb", "e.3mf"):
            run = self.bob("convert", self.dir / {"d.glb": "c.3mf", "e.3mf": "d.glb"}[name], self.dir / name)
            self.assertEqual(run.returncode, 0, run.stderr)
        for name, size in (("d.glb", 0.0254), ("e.3mf", 25.4)):
            part, = json.loads(self.bob("inspect", "--json", self.dir / name).stdout)["parts"].values()
            self.assertAlmostEqual(part["volume"] / size ** 3, 12, places=3)
        for args, message in (([], "convert needs a file to read"), (["a.glb"], "convert needs a file to read"),
                              ([self.dir / "a.glb", "x.foo"], "unsupported output format")):
            run = self.bob("convert", *args)
            self.assertEqual(run.returncode, 1)
            self.assertIn(message, run.stderr)

    def test_damaged_files_are_errors(self):
        doc, data = gltf([{"name": "one", "mesh": 0}])
        head = "ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\nelement face 6\nproperty list uchar int vertex_indices\nend_header\n"
        rows = ["%d %d %d" % p for p in CORNERS] + ["4 %d %d %d %d" % q for q in QUADS]
        whole = {"glb": glb(doc, data), "3mf": three_mf(f'<object id="1">{MESH}</object>', '<item objectid="1"/>'),
                 "ply": (head + "\n".join(rows)).encode(), "off": ("OFF\n8 6 0\n" + "\n".join(rows)).encode()}
        chance = random.Random(1)
        for kind, good in whole.items():
            path = self.dir / f"x.{kind}"
            for n in range(60):
                bad = bytearray(good)
                for _ in range(chance.choice((1, 1, 3))):
                    at = chance.randrange(len(bad))
                    how = chance.randrange(4)
                    if how == 0:
                        bad[at] = chance.randrange(256)
                    elif how == 1:
                        bad[at:at + 4] = struct.pack("<I", chance.choice((0, 0x7FFFFFFF, 0xFFFFFFFF)))
                    elif how == 2:
                        bad[at:at] = b"99999999999"
                    else:
                        del bad[at:at + chance.choice((1, 9, 999))]
                    bad = bad or bytearray(b"x")
                path.write_bytes(bad)
                run = subprocess.run([BOB, "inspect", path], capture_output=True, timeout=20)
                self.assertIn(run.returncode, (0, 1), (kind, n))
                self.assertEqual(run.returncode, int(run.stderr.startswith(b"error: ")), (kind, n, run.stderr))

    def test_small_files_that_ask_for_much(self):
        circle, data = gltf([{"children": [1]}, {"children": [0], "mesh": 0}])
        copies, _ = gltf([{"mesh": 0}] * 40000, scene=range(40000))
        many, _ = gltf([{"mesh": 0}])
        many["accessors"][0]["count"] = 10 ** 18
        laughs = f'<object id="0">{MESH}</object>' + "".join(
            f'<object id="{n}"><components>' + f'<component objectid="{n - 1}"/>' * 10 + "</components></object>" for n in range(1, 30))
        head = "ply\nformat binary_little_endian 1.0\nelement vertex 99999999999999\nproperty float x\nend_header\n"
        for name, bad in {"a.glb": glb(circle, data), "b.glb": glb(copies, data), "c.glb": glb(many, data),
                          "d.3mf": three_mf(laughs, '<item objectid="29"/>'), "e.ply": head.encode(), "f.off": b"OFF 1e18 1e18 0",
                          "g.3mf": three_mf('<object id="1"><components><component objectid="1"/></components></object>', '<item objectid="1"/>'),
                          "h.glb": b"", "i.3mf": b"PK\5\6" + b"\xff" * 18}.items():
            (self.dir / name).write_bytes(bad)
            run = self.bob("inspect", self.dir / name)
            self.assertEqual(run.returncode, 1, name)
            self.assertIn("empty, broken or cut short", run.stderr, name)


if __name__ == "__main__":
    unittest.main()
