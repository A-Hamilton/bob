"""Read Bob's core 3MF exports without Bob's implementation."""
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
MODEL = "3D/3dmodel.model"


def evaluate(script, path, *opts):
    return subprocess.run([BOB, "eval", "--out", path, *opts, "-"],
                          text=True, input=script, capture_output=True, timeout=10)


class Core3MF(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "result.3mf"

    def export(self, script, *opts):
        run = evaluate(script, self.path, *opts)
        self.assertEqual(run.returncode, 0, run.stderr)
        first = self.path.read_bytes()
        with ZipFile(self.path) as archive:
            self.assertEqual(set(archive.namelist()), {MODEL, "[Content_Types].xml", "_rels/.rels"})
            self.assertIsNone(archive.testzip())
            self.assertTrue(all(entry.compress_type == ZIP_DEFLATED for entry in archive.infolist()))
            model = ET.fromstring(archive.read(MODEL))
        run = evaluate(script, self.path, *opts)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(self.path.read_bytes(), first)
        return model

    def test_3mf_retains_named_geometry_and_colors(self):
        model = self.export('units("mm"); red=box(10)|color(1,0,0); '
                            'blue=box(2,4,6,at=(15,2,3))|color(0,0,1)', "--scene")
        self.assertEqual(model.get("unit"), "millimeter")
        resources = model.find(CORE + "resources")
        base = resources.find(CORE + "basematerials")
        build = model.find(CORE + "build")
        objects = {o.get("name"): o for o in resources.findall(CORE + "object")}
        self.assertEqual(set(objects), {"red", "blue"})
        self.assertEqual({b.get("objectid") for b in build}, {o.get("id") for o in objects.values()})
        for name, rgb, extent, center in (("red", "#FF0000", (10, 10, 10), (0, 0, 0)),
                                           ("blue", "#0000FF", (2, 4, 6), (15, 2, 3))):
            obj = objects[name]
            self.assertEqual(obj.get("pid"), base.get("id"))
            self.assertEqual(base[int(obj.get("pindex"))].get("displaycolor"), rgb)
            vertices = obj.findall(".//" + CORE + "vertex")
            triangles = obj.findall(".//" + CORE + "triangle")
            self.assertEqual((len(vertices), len(triangles)), (8, 12))
            for i, axis in enumerate("xyz"):
                coords = [float(v.get(axis)) for v in vertices]
                self.assertAlmostEqual(max(coords) - min(coords), extent[i])
                self.assertAlmostEqual((max(coords) + min(coords)) / 2, center[i])
            edges = {}
            for t in triangles:
                a, b, c = (int(t.get(k)) for k in ("v1", "v2", "v3"))
                for edge in ((a, b), (b, c), (c, a)):
                    self.assertNotIn(edge, edges)
                    edges[edge] = True
            self.assertTrue(all((b, a) in edges for a, b in edges), name)

    def test_default_units_and_last_part(self):
        model = self.export("ignored=box(1); cube=box(0.02)")
        objects = model.findall(".//" + CORE + "object")
        self.assertEqual([o.get("name") for o in objects], ["cube"])
        x = [float(v.get("x")) for v in model.findall(".//" + CORE + "vertex")]
        self.assertAlmostEqual(max(x) - min(x), 20)

    def test_uses_the_script_unit_aliases(self):
        for unit, scale in ((" Metres ", 1000), ("CENTIMETRES", 10),
                            ("millimeters", 1), ("Microns", .001),
                            ("inches", 25.4), ("feet", 304.8)):
            with self.subTest(unit=unit):
                model = self.export(f'units("{unit}"); block=box(2)')
                x = [float(v.get("x")) for v in model.findall(".//" + CORE + "vertex")]
                self.assertAlmostEqual(max(x) - min(x), 2 * scale)

    def test_rejects_unknown_units_without_truncating_destination(self):
        self.path.write_text("previous")
        run = evaluate('units("invalid"); cube=box(1)', self.path)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("units: unknown unit", run.stderr)
        self.assertEqual(self.path.read_text(), "previous")

    def test_empty_scene_does_not_create_a_file(self):
        run = evaluate("a=1", self.path, "--scene")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("3MF: no parts", run.stderr)
        self.assertFalse(self.path.exists())

    def test_rejects_an_open_mesh_without_truncating_destination(self):
        triangle = self.path.with_suffix(".obj")
        triangle.write_text("v 0 0 0\nv 0 1 0\nv 1 0 0\nf 1 2 3\n", encoding="utf-8")
        self.path.write_bytes(b"previous")
        run = evaluate(f'units("mm"); sheet=load("{triangle.as_posix()}")', self.path)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("3MF: need a closed mesh for sheet", run.stderr)
        self.assertEqual(self.path.read_bytes(), b"previous")

    def test_rejects_inside_out_and_flat_closed_meshes(self):
        mesh = self.path.with_suffix(".obj")
        for fourth in ("0 0 10", "2 2 0"):
            with self.subTest(fourth=fourth):
                mesh.write_text(f"v 0 0 0\nv 10 0 0\nv 0 10 0\nv {fourth}\n"
                                "f 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n",
                                encoding="utf-8")
                run = evaluate(f'units("mm"); solid=load("{mesh.as_posix()}")', self.path)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("3MF: need positive volume for solid", run.stderr)
                self.assertFalse(self.path.exists())

    def test_rejects_inconsistent_winding(self):
        mesh = self.path.with_suffix(".obj")
        mesh.write_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nv 0 0 10\n"
                        "f 1 2 3\nf 1 2 4\nf 1 4 3\nf 2 3 4\n", encoding="utf-8")
        run = evaluate(f'units("mm"); solid=load("{mesh.as_posix()}")', self.path)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("3MF: need a closed mesh for solid", run.stderr)
        self.assertFalse(self.path.exists())

    def test_retains_a_cavity_and_a_disjoint_positive_shell(self):
        mesh = self.path.with_suffix(".obj")
        source = ""
        for i, origin, size, inward in ((0, (0, 0, 0), 10, False),
                                        (4, (1, 1, 1), 1, True),
                                        (8, (15, 0, 0), 3, False)):
            for dx, dy, dz in ((0, 0, 0), (size, 0, 0), (0, size, 0), (0, 0, size)):
                source += f"v {origin[0] + dx} {origin[1] + dy} {origin[2] + dz}\n"
            for a, b, c in ((1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)):
                if inward:
                    b, c = c, b
                source += f"f {i+a} {i+b} {i+c}\n"
        mesh.write_text(source, encoding="utf-8")
        model = self.export(f'units("mm"); solids=load("{mesh.as_posix()}")')
        vertices = [tuple(float(v.get(k)) for k in "xyz")
                    for v in model.findall(".//" + CORE + "vertex")]
        triangles = [tuple(int(t.get(k)) for k in ("v1", "v2", "v3"))
                     for t in model.findall(".//" + CORE + "triangle")]
        self.assertEqual((len(vertices), len(triangles)), (12, 12))
        volume6 = 0
        for i, j, k in triangles:
            a, b, c = vertices[i], vertices[j], vertices[k]
            volume6 += sum(a[q] * (b[(q+1)%3] * c[(q+2)%3] - b[(q+2)%3] * c[(q+1)%3])
                           for q in range(3))
        self.assertEqual(volume6, 10**3 - 1**3 + 3**3)

    def test_batch_matches_single_export(self):
        src = self.path.parent / "block.pipe"
        src.write_text('units("mm"); block=box(4,5,6)', encoding="utf-8")
        self.export(src.read_text(encoding="utf-8"))
        run = subprocess.run([BOB, "eval", "--out-dir", src.parent, "--ext", "3mf", src],
                             text=True, capture_output=True, timeout=10)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        self.assertEqual((src.parent / "block.3mf").read_bytes(), self.path.read_bytes())


if __name__ == "__main__":
    unittest.main()
