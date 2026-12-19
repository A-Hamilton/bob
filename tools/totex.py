#!/usr/bin/env python3
"""Converts a photo (JPEG, PNG, anything PIL reads) into the Radiance .hdr texture Bob reads
for mat(texture=, rough_tex=, bump_tex=).

    tools/totex.py in.jpg out.hdr [--max 1024] [--linear]

Colour photos are sRGB and get decoded to linear light; pass --linear for data maps
(roughness, bump/height) so their values pass through unchanged. --max caps the longer side.
"""
import math
import sys

from PIL import Image


def rle(row):
    """Radiance run-length coding of one channel of one scanline."""
    out, i, n = bytearray(), 0, len(row)
    while i < n:
        j = i
        while j < n and j - i < 127 and row[j] == row[i]:
            j += 1
        if j - i >= 4:
            out += bytes((128 + j - i, row[i]))
            i = j
            continue
        j = i
        while j < n and j - i < 128 and not (j + 3 < n and row[j] == row[j + 1] == row[j + 2] == row[j + 3]):
            j += 1
        out.append(j - i)
        out += bytes(row[i:j])
        i = j
    return out


def main(a):
    if len(a) < 2:
        sys.exit(__doc__)
    cap = int(a[a.index("--max") + 1]) if "--max" in a else 1024
    im = Image.open(a[0]).convert("RGB")
    s = min(1.0, cap / max(im.size))
    if s < 1:
        im = im.resize((max(8, round(im.width * s)), max(8, round(im.height * s))), Image.LANCZOS)
    w, h = im.size
    lut = [v / 255 if "--linear" in a else ((v / 255) / 12.92 if v <= 10 else ((v / 255 + 0.055) / 1.055) ** 2.4) for v in range(256)]
    px = im.tobytes()
    out = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (h, w))
    for y in range(h):
        ch = [bytearray(w) for _ in range(4)]
        for x in range(w):
            k = (y * w + x) * 3
            c = (lut[px[k]], lut[px[k + 1]], lut[px[k + 2]])
            m = max(c)
            if m > 1e-32:
                f, e = math.frexp(m)
                f = f * 256 / m
                for i in range(3):
                    ch[i][x] = min(255, int(c[i] * f))
                ch[3][x] = e + 128
        out += bytes((2, 2, w >> 8, w & 255))
        for c in ch:
            out += rle(c)
    with open(a[1], "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main(sys.argv[1:])
