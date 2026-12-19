"""Optional STEP inspection tests using synthetic, independently checked solids."""
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.gp import gp_Ax1, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from bob_cad import inspect_step


def step(shape):
    stream = io.BytesIO()
    writer = STEPControl_Writer()
    if writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone or writer.WriteStream(stream) != IFSelect_RetDone:
        raise RuntimeError("STEP fixture generation failed")
    return stream.getvalue()


def assembly():
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    root = tool.NewShape()
    pin = tool.AddShape(BRepPrimAPI_MakeCylinder(4, 20).Shape(), False)
    TDataStd_Name.Set_s(pin, TCollection_ExtendedString("Pin"))
    tool.AddComponent(root, pin, TopLoc_Location())
    moved = gp_Trsf()
    moved.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 1, 0)), math.pi / 2)
    moved.SetTranslationPart(gp_Vec(30, 0, 0))
    tool.AddComponent(root, pin, TopLoc_Location(moved))
    tool.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    stream = io.BytesIO()
    if not writer.Transfer(doc) or writer.Writer().WriteStream(stream) != IFSelect_RetDone:
        raise RuntimeError("Assembly fixture generation failed")
    return stream.getvalue()


class CadInspection(unittest.TestCase):
    def test_curved_solid(self):
        data = inspect_step(step(BRepPrimAPI_MakeSphere(10).Shape()))
        solid, = data["solids"]
        self.assertEqual(data["unit"], "mm")
        self.assertAlmostEqual(solid["volume"], 4000 * math.pi / 3, places=5)
        self.assertIn("Sphere", {f["type"] for f in solid["surfaces"]})

    def test_rotated_assembly_occurrences(self):
        data = inspect_step(assembly(), point=(40, 5, 0))
        self.assertEqual(len(data["solids"]), 2)
        first, last = sorted(data["solids"], key=lambda solid: solid["center"][0])
        self.assertEqual(first["path"][-1], "Pin")
        self.assertEqual(last["path"][-1], "Pin")
        self.assertAlmostEqual(first["center"][2], 10)
        self.assertAlmostEqual(last["center"][0], 40)
        self.assertAlmostEqual(first["volume"], 320 * math.pi, places=5)
        self.assertAlmostEqual(last["volume"], first["volume"], places=5)
        self.assertAlmostEqual(data["probe"]["distance"], 1)
        self.assertAlmostEqual(abs(data["probe"]["surface"]["axis"][0]), 1)

    def test_nearest_trimmed_bore(self):
        block = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 0), 20, 20, 15).Shape()
        drill = BRepPrimAPI_MakeCylinder(3, 20).Shape()
        report = inspect_step(step(BRepAlgoAPI_Cut(block, drill).Shape()), point=(2, 0, 5))
        self.assertAlmostEqual(report["solids"][0]["volume"], 6000 - 135 * math.pi, places=5)
        self.assertAlmostEqual(report["probe"]["distance"], 1)
        self.assertEqual(report["probe"]["surface"]["type"], "Cylinder")
        self.assertAlmostEqual(report["probe"]["surface"]["diameter"], 6)
        self.assertTrue(report["probe"]["surface"]["internal"])

    def test_converts_centimetres_to_millimetres(self):
        raw = step(BRepPrimAPI_MakeBox(2, 3, 4).Shape())
        mm = b"SI_UNIT(.MILLI.,.METRE.)"
        self.assertIn(mm, raw)
        report = inspect_step(raw.replace(mm, b"SI_UNIT(.CENTI.,.METRE.)"))
        solid, = report["solids"]
        self.assertEqual(report["unit"], "mm")
        self.assertAlmostEqual(solid["volume"], 24000)
        for actual, expected in zip(solid["center"], (10, 15, 20)):
            self.assertAlmostEqual(actual, expected)

    def test_rejects_loose_surface(self):
        face = BRepBuilderAPI_MakeFace(gp_Pln(), 0, 2, 0, 3).Face()
        with self.assertRaisesRegex(ValueError, "closed solid bodies"):
            inspect_step(step(face))

    def test_rejects_non_step(self):
        with self.assertRaisesRegex(ValueError, "STEP file"):
            inspect_step(b"not a STEP file")

    def test_rejects_nonfinite_probe(self):
        raw = step(BRepPrimAPI_MakeBox(1, 2, 3).Shape())
        with self.assertRaisesRegex(ValueError, "finite coordinates"):
            inspect_step(raw, point=(0, 0, math.nan))

    def test_cli_prints_json_without_writing_files(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "sized block.step"
            raw = step(BRepPrimAPI_MakeBox(2, 3, 4).Shape())
            path.write_bytes(raw)
            run = subprocess.run([sys.executable, str(TOOLS / "bob_cad.py"), str(path)],
                                 cwd=temp, capture_output=True, text=True, check=True)
            report = json.loads(run.stdout)
            self.assertEqual(report["unit"], "mm")
            self.assertAlmostEqual(report["solids"][0]["volume"], 24)
            self.assertEqual(list(Path(temp).iterdir()), [path])
            self.assertEqual(path.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
