#!/usr/bin/env python3
"""Exercise Bob 1.0's CSS sRGB input and native material output."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()


def artifacts(script, *, render=False):
    with TemporaryDirectory() as directory:
        glb = Path(directory) / "paint.glb"
        png = Path(directory) / "paint.png"
        command = [str(BOB), "eval", "--out", str(glb)]
        if render:
            command += ["--render", str(png)]
            script += """
camera((4,3,2),(0,0,0))
render(size=(32,32),spp=8,bounces=2,seed=17,threads=1,denoise=false)
"""
        subprocess.run(command + ["-"], input=script, text=True, capture_output=True,
                       timeout=30, check=True)
        data = glb.read_bytes()
        magic, version, size, n, chunk_type = struct.unpack_from("<4sIII4s", data)
        assert (magic, version, size, chunk_type) == (b"glTF", 2, len(data), b"JSON")
        material, = json.loads(data[20:20 + n])["materials"]
        return material, png.read_bytes() if render else None


class MaterialColors(unittest.TestCase):
    def assert_factors(self, material, expected):
        actual = material["pbrMetallicRoughness"]["baseColorFactor"]
        for value, reference in zip(actual, expected, strict=True):
            self.assertAlmostEqual(value, reference, places=6)

    def test_srgb_decodes_rgb_at_and_above_the_knee_without_decoding_alpha(self):
        material, _ = artifacts('p=box(2) | mat("paint", color=(0.04045, 0.5, 1, 0.6))')
        # IEC 61966-2-1 reference linear values; alpha is already linear.
        self.assert_factors(material, (0.0031308049535603713, 0.21404114048223255, 1, 0.6))
        self.assertEqual(material["alphaMode"], "BLEND")

    def test_glb_clamps_finite_out_of_range_material_factors(self):
        fixtures = (
            ("color=(1.2,0,-0.2), alpha=1.5, metallic=-0.1, roughness=1.2",
             (1, 0, 0, 1), 0, 1, None),
            ("color=(0.25,0.5,0.75,-0.3), metallic=1.2, roughness=-0.2",
             (0.05087608817155679, 0.21404114048223255, 0.5225215539683921, 0), 1, 0, "BLEND"),
        )
        for options, factors, metallic, roughness, mode in fixtures:
            with self.subTest(options=options):
                material, _ = artifacts(f'p=box(2) | mat("paint", {options})')
                self.assert_factors(material, factors)
                self.assertEqual(material["pbrMetallicRoughness"]["metallicFactor"], metallic)
                self.assertEqual(material["pbrMetallicRoughness"]["roughnessFactor"], roughness)
                self.assertEqual(material.get("alphaMode"), mode)

    def test_glb_retains_nonfinite_zero_fallback_and_uses_resulting_alpha_mode(self):
        material, _ = artifacts(
            'p=box(2) | mat("paint", color=(exp(1000),0,0),'
            ' alpha=exp(1000), metallic=exp(1000), roughness=exp(1000))'
        )
        self.assert_factors(material, (0, 0, 0, 0))
        self.assertEqual(material["pbrMetallicRoughness"]["metallicFactor"], 0)
        self.assertEqual(material["pbrMetallicRoughness"]["roughnessFactor"], 0)
        self.assertEqual(material.get("alphaMode"), "BLEND")

    def test_hex_and_numeric_srgb_match_in_glb_and_native_render(self):
        script = 'p=box(2) | mat("paint", color=%s, alpha=0.6)'
        hex_paint, hex_pixels = artifacts(script % '"#804020"', render=True)
        num_paint, num_pixels = artifacts(script % '(128/255, 64/255, 32/255)', render=True)
        _, other_pixels = artifacts(script % '"#208040"', render=True)
        self.assert_factors(hex_paint, (0.21586050011389926, 0.05126945837404324, 0.014443843596092545, 0.6))
        self.assertEqual(hex_paint, num_paint)
        self.assertTrue(hex_pixels.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(hex_pixels, num_pixels)
        self.assertNotEqual(hex_pixels, other_pixels)


if __name__ == "__main__":
    unittest.main()
