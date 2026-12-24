"""The renderer's tree finds the same hits as trying every triangle (bench/walk.rs), with rustc and Bob's
sources as Rust (tools/metal/compat.py). Run with python3 bench/test_walk.py."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/metal"))

from compat import translate  # noqa: E402


@unittest.skipUnless(shutil.which("rustc"), "rustc is not installed")
class Walk(unittest.TestCase):
    def test_every_triangle(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            translate(work)
            (work / "render").mkdir(exist_ok=True)
            shutil.copy(ROOT / "tools/metal/lanes.rs", work / "render")
            with open(work / "render.rs", "a", encoding="utf-8") as f:
                f.write((ROOT / "bench/walk.rs").read_text(encoding="utf-8"))
            r = subprocess.run(["rustc", "--edition=2021", "--test", "-O", "-A", "warnings", "main.rs", "-o", "walk"],
                               cwd=work, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            r = subprocess.run([work / "walk", "walk::", "--nocapture"], capture_output=True, text=True, timeout=120)
            print(r.stdout[-6000:])
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
