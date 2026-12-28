"""PLY, OFF, AMF, DAE, X3D, VRML, USDA and USDZ files that Bob writes, read with the standard library."""
import base64
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET
import zipfile

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
SCRIPT = '''units("mm")
plate = box(60,40,8) | cut(cyl(r=6,h=20,segs=32)) | color(1,0,0) | mat(roughness=0.25)
group("arm/up <1>", ["plate"], pivot=(1,2,3))
ball = sphere(5,at=(0,0,30)) | color(0,0.5,0) | mat(metallic=1)
'''
VOLUMES = {"plate": 18301.0, "ball": 515.2}


def numbers(s):
    return [float(x) for x in re.findall(r"[-+.\deE]+", s)]


def rows(xs, n=3):
    assert len(xs) % n == 0
    return [tuple(xs[i:i + n]) for i in range(0, len(xs), n)]


def volume(ps, ts):
    six = 0
    for t in ts:
        a, b, c = (ps[int(i)] for i in t)
        six += a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    return six / 6


def tree(data):
    """The XML without its namespaces."""
    root = ET.fromstring(data)
    for e in root.iter():
        e.tag = e.tag.split("}")[-1]
    return root


class Formats(unittest.TestCase):
    def export(self, kind, script=SCRIPT):
        with TemporaryDirectory() as folder:
            path = Path(folder) / f"out.{kind}"
            run = subprocess.run([BOB, "eval", "--scene", "--out", path, "-"], input=script, text=True, capture_output=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            return path.read_bytes()

    def solid(self, ps, ts, want, size=1.0, normals=None):
        self.assertAlmostEqual(volume(ps, ts) * size ** 3 / want, 1, places=3)
        if normals is not None:
            self.assertEqual(len(normals), len(ps))
            self.assertTrue(all(abs(sum(x * x for x in n) - 1) < 1e-3 for n in normals))

    def glb(self, script):
        data = self.export("glb", script)
        return json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])

    def test_glb(self):
        """glTF is in metres: a scene in another unit is the same under one node that scales it."""
        script = """
plate = box(60,40,8) | color(1,0,0)
group("arm/up", ["plate"], pivot=(1,2,3))
rig = skeleton([("low",(0,0,0),(0,0,20),0),("high",0,(0,0,40),"low")])
bar = box(5,5,40,z0=0) | bind(pose(rig, high=(40*t,0,0)))
ball = sphere(5,at=(0,0,30+t))
camera((90,0,0),(0,0,0))
light("point",at=(0,0,50),power=100)
sun((0,0,-1),strength=3)
render(frames=3,fps=2)
"""
        for unit, metres in (("mm", 0.001), ("in", 0.0254)):
            plain, doc = self.glb(script), self.glb(f'units("{unit}")\n{script}')
            top, = doc["scenes"][0]["nodes"]
            self.assertEqual(top, len(plain["nodes"]))
            node = doc["nodes"].pop()
            self.assertEqual((node["name"], node["children"]), ("units", plain["scenes"][0]["nodes"]))
            for x in node["scale"]:
                self.assertAlmostEqual(x, metres)
            for key in ("nodes", "skins", "animations", "accessors", "cameras"):
                self.assertEqual(doc[key], plain[key], key)
            # A lamp a thousandth as far away needs a millionth of the power for the same light.
            (lamp, sun), (lamp0, sun0) = (d["extensions"]["KHR_lights_punctual"]["lights"] for d in (doc, plain))
            self.assertEqual(sun, sun0)
            self.assertAlmostEqual(lamp["intensity"] / lamp0["intensity"] / metres ** 2, 1, places=4)

    def test_ply(self):
        lines = self.export("ply").decode("ascii").splitlines()
        body = lines.index("end_header") + 1
        n = int(next(l for l in lines if l.startswith("element vertex")).split()[2])
        m = int(next(l for l in lines if l.startswith("element face")).split()[2])
        self.assertEqual(len(lines), body + n + m)
        vs = [numbers(l) for l in lines[body:body + n]]
        ts = [numbers(l)[1:] for l in lines[body + n:]]
        self.solid(vs, ts, sum(VOLUMES.values()))
        self.assertEqual({tuple(v[3:]) for v in vs}, {(255, 0, 0), (0, 128, 0)})

    def test_off(self):
        lines = self.export("off").decode("ascii").splitlines()
        n, m, _ = map(int, lines[1].split())
        self.assertEqual((lines[0], len(lines)), ("OFF", n + m + 2))
        self.solid([numbers(l) for l in lines[2:n + 2]], [numbers(l)[1:] for l in lines[n + 2:]], sum(VOLUMES.values()))

    def test_amf(self):
        root = tree(self.export("amf"))
        self.assertEqual(root.get("unit"), "millimeter")
        names = {}
        for o in root.iter("object"):
            ps = [[float(c.find(k).text) for k in "xyz"] for c in o.iter("coordinates")]
            ts = [[int(t.find(k).text) for k in ("v1", "v2", "v3")] for t in o.iter("triangle")]
            names[o.find("metadata").text] = root.find(f"material[@id='{o.find('mesh/volume').get('materialid')}']")
            self.solid(ps, ts, VOLUMES[o.find("metadata").text])
        self.assertEqual([names["plate"].find(f"color/{c}").text for c in "rgb"], ["1", "0", "0"])

    def test_dae(self):
        root = tree(self.export("dae"))
        ids = {e.get("id"): e for e in root.iter() if e.get("id")}
        self.assertEqual(len(ids), sum(1 for e in root.iter() if e.get("id")))
        at = lambda e, key: ids[e.get(key)[1:]]
        seen = []
        for node in root.iter("node"):
            mesh = at(node.find("instance_geometry"), "url").find("mesh")
            tri = mesh.find("triangles")
            ends = {i.get("semantic"): at(i, "source") for i in at(tri.find("input"), "source").iter("input")}
            got = []
            for e in (ends["POSITION"], ends["NORMAL"]):
                xs = numbers(e.find("float_array").text)
                self.assertEqual((len(xs), len(xs) // 3), (int(e.find("float_array").get("count")), int(e.find(".//accessor").get("count"))))
                got.append(rows(xs))
            ts = rows(numbers(tri.find("p").text))
            self.assertEqual(len(ts), int(tri.get("count")))
            self.solid(got[0], ts, VOLUMES[node.get("name")], 1000, got[1])
            seen.append(at(at(node.find(".//instance_material"), "target").find("instance_effect"), "url").find(".//diffuse/color").text)
        self.assertEqual(seen, ["1 0 0 1", "0 0.5 0 1"])

    def test_x3d(self):
        root = tree(self.export("x3d"))
        for node, name in zip(root.iter("Transform"), VOLUMES, strict=True):
            self.assertEqual(node.get("DEF"), name)
            self.solid(rows(numbers(node.find(".//Coordinate").get("point"))), rows(numbers(node.find(".//IndexedTriangleSet").get("index"))),
                       VOLUMES[name], 1000, rows(numbers(node.find(".//Normal").get("vector"))))

    def test_wrl(self):
        text = self.export("wrl").decode("ascii")
        self.assertTrue(text.startswith("#VRML V2.0 utf8\n"))
        self.assertEqual((text.count("{"), text.count("[")), (text.count("}"), text.count("]")))
        for part, name in zip(text.split("DEF ")[1:], VOLUMES, strict=True):
            get = lambda key: numbers(re.search(key + r"\[([^]]*)\]", part)[1])
            faces = rows(get("coordIndex"), 4)
            self.assertEqual({f[3] for f in faces}, {-1})
            self.solid(rows(get("point")), [f[:3] for f in faces], VOLUMES[name], 1000, rows(get("vector")))

    def usd(self, text):
        self.assertTrue(text.startswith("#usda 1.0\n"))
        self.assertEqual((text.count("{"), text.count("[")), (text.count("}"), text.count("]")))
        parts = re.split(r'\ndef Xform "', text)[1:]
        self.assertEqual([p.split('"')[0] for p in parts], ["model", "plate", "ball"])
        for part, (name, want) in zip(parts[1:], VOLUMES.items(), strict=True):
            get = lambda key: numbers(re.search(key + r"=\[([^]]*)\]", part)[1])
            ps, ts = rows(get(r"points")), rows(get("faceVertexIndices"))
            self.assertEqual(get("faceVertexCounts"), [3] * len(ts))
            self.solid(ps, ts, want, 1000, rows(get("normals")))
            self.assertEqual(rows(get("extent")), [tuple(f(p[k] for p in ps) for k in range(3)) for f in (min, max)])
            self.assertIn(f"material:binding=</model/{name}/look>", part)
        self.assertIn("diffuseColor=(1,0,0)", parts[1])
        self.assertIn("roughness=0.25", parts[1])
        self.assertIn("metallic=1", parts[2])

    def test_usda(self):
        self.usd(self.export("usda").decode())

    def test_usdz(self):
        data = self.export("usdz")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertIsNone(z.testzip())
            info, = z.infolist()
            self.assertEqual((info.filename, info.compress_type), ("model.usda", zipfile.ZIP_STORED))
            text = z.read(info)
        # The data of each file in a USDZ starts at a multiple of 64 bytes.
        self.assertEqual(data.index(text) % 64, 0)
        self.usd(text.decode())

    def test_names_that_are_no_identifiers(self):
        names = ["a b", "a-b", "a_b_1", "7", 'say "<\u00e9>"', "a_b_0"]
        spots = base64.b64encode(struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)).decode()
        doc = {"scene": 0, "scenes": [{"nodes": list(range(len(names)))}], "nodes": [{"name": n, "mesh": 0} for n in names],
               "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
               "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
               "bufferViews": [{"buffer": 0, "byteLength": 36}], "buffers": [{"byteLength": 36, "uri": "data:;base64," + spots}]}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "a.gltf"
            path.write_text(json.dumps(doc))
            text = self.export("usda", f'load("{path.as_posix()}", parts=true)').decode()
            found = re.findall(r'def Xform "([A-Za-z_]\w*)"\(displayName=("(?:[^"\\]|\\.)*")\)', text)
            self.assertEqual([json.loads(n) for _, n in found], names)
            self.assertEqual(len({i for i, _ in found}), len(names))
            root = tree(self.export("dae", f'load("{path.as_posix()}", parts=true)'))
            self.assertEqual([n.get("name") for n in root.iter("node")], names)

    def test_a_part_goes_round(self):
        for kind in ("ply", "off"):
            with TemporaryDirectory() as folder:
                path = Path(folder) / f"a.{kind}"
                path.write_bytes(self.export(kind))
                run = subprocess.run([BOB, "inspect", "--json", path], capture_output=True, text=True, timeout=20)
                self.assertEqual(run.returncode, 0, run.stderr)
                part, = json.loads(run.stdout)["parts"].values()
                self.assertTrue(part["watertight"])
                self.assertAlmostEqual(part["volume"], sum(VOLUMES.values()), delta=0.1)


if __name__ == "__main__":
    unittest.main()
