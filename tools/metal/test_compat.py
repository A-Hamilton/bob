"""The Metal compatibility conversion and patches, and the hooks for Windows, apply to the current sources."""
import importlib.util
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from compat import convert, translate  # noqa: E402
from build import prepare  # noqa: E402


class Compat(unittest.TestCase):
    def test_real_and_text_convert(self):
        for name in ("real", "text"):
            with self.subTest(name=name):
                source = (ROOT / "src" / (name + ".rt")).read_text(encoding="utf-8")
                code = convert(name, source)
                self.assertIn("pub ", code)
                self.assertNotIn("#[unconfined]", code)

    @unittest.skipUnless(shutil.which("patch"), "patch is not installed")
    def test_prepare_applies_to_current_sources(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            prepare(work)
            for name in ("main.rs", "cli.rs", "render.rs", "real.rs", "text.rs"):
                self.assertTrue((work / name).is_file(), name)
            self.assertTrue((work / "main.rs").stat().st_size > 0)

    def test_the_hooks_for_windows_find_their_places(self):
        spec = importlib.util.spec_from_file_location("native", HERE.parent / "native/build.py")
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            translate(work)
            native.host(work)
            native.words(work)
            native.windows(work)
            self.assertIn("crate::host::args()", (work / "cli.rs").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
