#!/usr/bin/env python3
"""Exercise native photo maps in Bob's path tracer using generated Radiance RGBE tiles.

Run with BOB=/path/to/bob python3 bench/test_photo_maps.py.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
WIDTH, HEIGHT = 48, 40


def write_tile(path, rgb):
    # Eight columns use the standard Radiance scanline marker and literal packets.
    # With exponent 128, each mantissa decodes to its byte value divided by 256.
    size = 8
    data = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 8 +X 8\n")
    for _ in range(size):
        data.extend((2, 2, 0, size))
        for channel in zip(*[(*rgb(x), 128) for x in range(size)]):
            data.extend((size, *channel))
    path.write_bytes(data)


class PhotoMaps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def render(self, material):
        script = self.dir / "tile.pipe"
        script.write_text(f"""\
panel = box(2, 2, 0.15) | mat("sample", {material})
world(color=(0.6,0.6,0.6),strength=0.2)
light("area",at=(-1,-1,3),look=(0,0,0),size=1.2,power=35)
camera((0,-2,3),(0,0,0),fov=36)
render(size=({WIDTH},{HEIGHT}),spp=12,bounces=2,seed=17,threads=1,denoise=false,ground=false)
""", encoding="utf-8")
        frame = self.dir / "tile.y4m"
        frame.unlink(missing_ok=True)
        run = subprocess.run([str(BOB), "render", "-q", "--out", frame.name, script.name],
                             cwd=self.dir, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        header, marker, pixels = frame.read_bytes().split(b"\n", 2)
        self.assertTrue(header.startswith(f"YUV4MPEG2 W{WIDTH} H{HEIGHT} ".encode()))
        self.assertEqual(marker, b"FRAME")
        self.assertIn(b"C420jpeg", header.split())
        self.assertEqual(len(pixels), WIDTH * HEIGHT * 3 // 2)
        return pixels

    def assert_maps_differ(self, a, b):
        self.assertGreater(sum(x != y for x, y in zip(a, b)), 100)

    def test_uniform_color_map_matches_linear_color_and_reads_changed_bytes(self):
        tile = self.dir / "albedo.hdr"
        write_tile(tile, lambda x: (128, 16, 8))
        mapped = self.render('texture="albedo.hdr"')
        # Photo maps are linear; colour numbers are sRGB, here linear 0.5, 0.0625, 0.03125.
        self.assertEqual(mapped, self.render("color=(0.735356983,0.277304177,0.193946850)"))
        # Reuse the same material and path, changing only the image content.
        write_tile(tile, lambda x: (8, 16, 128))
        self.assert_maps_differ(mapped, self.render('texture="albedo.hdr"'))

    def test_uniform_roughness_map_matches_numeric_roughness(self):
        write_tile(self.dir / "roughness.hdr", lambda x: (32, 32, 32))
        base = "color=(0.7,0.7,0.7),metallic=1,"
        mapped = self.render(base + 'rough_tex="roughness.hdr"')
        self.assertEqual(mapped, self.render(base + "roughness=0.125"))
        self.assert_maps_differ(mapped, self.render(base + "roughness=0.75"))

    def test_spatial_bump_map_changes_shading_only_when_enabled(self):
        write_tile(self.dir / "height.hdr", lambda x: (128 if x < 4 else 32,) * 3)
        base = "color=(0.7,0.7,0.7),roughness=0.35"
        mapped = base + ',bump_tex="height.hdr",tscale=1'
        disabled = self.render(mapped + ",bump=0")
        self.assertEqual(disabled, self.render(base))
        self.assert_maps_differ(disabled, self.render(mapped + ",bump=2"))


if __name__ == "__main__":
    unittest.main()
