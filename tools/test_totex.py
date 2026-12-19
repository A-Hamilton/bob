"""Run with python tools/test_totex.py. Only Pillow and the stdlib are needed."""
import math
import unittest

from PIL import Image

from totex import rgbe_rows, rle


class TextureTests(unittest.TestCase):
    def test_packet_boundaries(self):
        for size in (1, 3, 4, 126, 127, 128, 129, 130, 131, 254, 255):
            # Include LF so dot-based matchers cannot silently skip a channel value.
            full, tail = divmod(size, 127)
            encoded = b"\xff\n" * full
            if tail >= 4:
                encoded += bytes([128 + tail, 10])
            elif tail:
                encoded += bytes([tail]) + b"\n" * tail
            self.assertEqual(rle(b"\n" * size), encoded)
        literal = bytes(range(128))
        self.assertEqual(rle(literal + b"ab" + b"x" * 4), b"\x80" + literal + b"\x02ab\x84x")
        self.assertEqual(rle(b""), b"")

    def test_rgbe_matches_scalar_conversion(self):
        # Exercise every (maximum byte, channel byte) pair, including black.
        image = Image.new("RGB", (256, 256))
        image.putdata([(r, g, min(r, g)) for r in range(256) for g in range(256)])
        for linear in (False, True):
            lut = [v / 255 if linear else ((v / 255) / 12.92 if v <= 10
                   else ((v / 255 + 0.055) / 1.055) ** 2.4) for v in range(256)]
            rows = list(rgbe_rows(image, lut))
            self.assertEqual(len(rows), 256)
            for y, row in enumerate(rows):
                expected = bytearray()
                for x in range(256):
                    values = (lut[y], lut[x], lut[min(x, y)])
                    peak = max(values)
                    if not peak:
                        expected.extend(b"\0" * 4)
                        continue
                    f, e = math.frexp(peak)
                    scale = f * 256 / peak
                    expected.extend(min(255, int(v * scale)) for v in values)
                    expected.append(e + 128)
                self.assertEqual(b"".join(map(bytes, zip(*row))), expected)

    def test_final_partial_strip(self):
        image = Image.new("RGB", (1024, 257), (255, 0, 0))
        image.putpixel((1023, 256), (0, 0, 255))
        rows = list(rgbe_rows(image, [v / 255 for v in range(256)]))
        self.assertEqual(len(rows), 257)
        self.assertEqual([ch[-1] for ch in rows[255]], [128, 0, 0, 129])
        self.assertEqual([ch[-1] for ch in rows[256]], [0, 0, 128, 129])


if __name__ == "__main__":
    unittest.main()
