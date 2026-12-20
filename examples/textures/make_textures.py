#!/usr/bin/env python3
"""Makes the procedural, tiling texture maps the *_real examples use (bark, plaster, flagstones,
rock, pebbles) as Radiance .hdr files in examples/textures/, which git ignores. Needs numpy and
PIL. Each texture gets _diffuse (sRGB colour decoded to linear), _rough and _bump (data).

    python3 examples/textures/make_textures.py
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOTEX = os.path.join(HERE, "..", "..", "tools", "totex.py")


def fbm(h, w, beta=2.0, sx=1.0, sy=1.0, lo=2.0, seed=0):
    """Tiling fractal noise in 0..1: random phases with amplitude 1/f^(beta/2), stretched by
    sx, sy (sx > sy makes vertical streaks)."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(h)[:, None] * h, np.fft.fftfreq(w)[None, :] * w
    f = np.sqrt((fx * sx) ** 2 + (fy * sy) ** 2)
    amp = np.where(f < lo, 0, 1 / np.maximum(f, 1e-9) ** (beta / 2))
    n = np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((h, w)))).real
    return (n - n.min()) / (n.max() - n.min())


def cells(h, w, n, seed=0, jitter=0.9):
    """Tiling Voronoi on an n x n jittered grid: (nearest distance, second distance, cell id),
    distances in cell widths."""
    rng = np.random.default_rng(seed)
    pts = np.stack(np.mgrid[0:n, 0:n], -1) + 0.5 + (rng.random((n, n, 2)) - 0.5) * jitter
    y, x = np.mgrid[0:h, 0:w]
    gy, gx = y * n / h, x * n / w
    d1, d2, ids = np.full((h, w), 9.0), np.full((h, w), 9.0), np.zeros((h, w), int)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cy, cx = (np.floor(gy).astype(int) + oy), (np.floor(gx).astype(int) + ox)
            p = pts[cy % n, cx % n]
            py = p[..., 0] + (cy - cy % n)
            px = p[..., 1] + (cx - cx % n)
            d = np.hypot(gy - py, gx - px)
            cid = (cy % n) * n + (cx % n)
            closer = d < d1
            d2 = np.where(closer, d1, np.minimum(d2, d))
            ids = np.where(closer, cid, ids)
            d1 = np.where(closer, d, d1)
    return d1, d2, ids


def mix(a, b, t):
    t = np.clip(t, 0, 1)[..., None]
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def save(name, colour, rough, bump):
    """colour in sRGB 0..1 (h, w, 3); rough and bump 0..1 (h, w)."""
    for kind, arr, lin in (("diffuse", colour, False), ("rough", rough, True), ("bump", bump, True)):
        png = os.path.join(HERE, f"_{name}_{kind}.png")
        a = np.clip(arr, 0, 1)
        Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(png)
        subprocess.run([sys.executable, TOTEX, png, os.path.join(HERE, f"{name}_{kind}.hdr")] + (["--linear"] if lin else []), check=True)
        os.unlink(png)


def bark():
    h, w = 1024, 512
    streak = fbm(h, w, 2.2, sx=1.0, sy=5.0, seed=1)
    ridges = 1 - np.abs(2 * fbm(h, w, 2.4, sx=1.0, sy=7.0, lo=3, seed=2) - 1) ** 0.6
    fine = fbm(h, w, 1.4, seed=3)
    height = 0.55 * ridges + 0.3 * streak + 0.15 * fine
    moss = np.clip((fbm(h, w, 3.0, seed=4) - 0.55) * 4, 0, 1) * (1 - height)
    c = mix([0.10, 0.08, 0.06], [0.42, 0.36, 0.30], height ** 1.4)
    c = mix(c, [0.25, 0.32, 0.12], moss * 0.8)
    save("bark", c, 0.75 + 0.2 * (1 - height), height)


def plaster():
    h = w = 1024
    blot = fbm(h, w, 3.2, seed=5)
    grain = fbm(h, w, 1.0, seed=6)
    crack = np.clip(1 - np.abs(fbm(h, w, 2.6, lo=3, seed=7) - 0.5) * 60, 0, 1) * (fbm(h, w, 3, seed=8) > 0.62)
    c = mix([0.80, 0.76, 0.68], [0.62, 0.57, 0.49], blot * 0.9 + grain * 0.2)
    c = mix(c, [0.35, 0.32, 0.28], crack * 0.6)
    height = 0.7 * blot * 0.3 + 0.5 * grain - crack * 0.4
    save("plaster", c, 0.85 + 0.1 * grain, (height - height.min()) / np.ptp(height))


def flagstone():
    h = w = 1024
    d1, d2, ids = cells(h, w, 6, seed=9, jitter=0.8)
    edge = np.clip((d2 - d1) * 6, 0, 1)
    rng = np.random.default_rng(10)
    tone = rng.random(36)[ids]
    tint = rng.random(36)[ids]
    fine = fbm(h, w, 1.6, seed=11)
    lump = fbm(h, w, 2.8, seed=12)
    stone = mix([0.40, 0.38, 0.34], [0.66, 0.62, 0.55], tone * 0.7 + fine * 0.3)
    stone = mix(stone, [0.45, 0.38, 0.30], tint * 0.5)
    c = mix([0.12, 0.11, 0.10], stone, edge ** 0.5)
    height = edge ** 0.4 * (0.75 + 0.15 * lump + 0.1 * fine)
    save("flagstone", c, 0.95 - 0.3 * edge * (1 - fine), height)


def rock():
    h = w = 1024
    big = fbm(h, w, 3.0, seed=13)
    mid = fbm(h, w, 2.0, seed=14)
    fine = fbm(h, w, 1.2, seed=15)
    height = 0.5 * big + 0.35 * mid + 0.15 * fine
    lichen = np.clip((fbm(h, w, 2.2, seed=16) - 0.62) * 6, 0, 1)
    c = mix([0.36, 0.34, 0.31], [0.72, 0.70, 0.65], height * 1.3 - 0.15)
    c = mix(c, [0.55, 0.52, 0.30], lichen * 0.7)
    save("rock", c, 0.8 + 0.15 * fine, height)


def pebbles():
    h = w = 1024
    d1, d2, ids = cells(h, w, 14, seed=17, jitter=0.9)
    rng = np.random.default_rng(18)
    tone, tint = rng.random(196)[ids], rng.random(196)[ids]
    dome = np.clip(1 - (d1 / np.maximum(d1 + (d2 - d1) * 0.5, 1e-6)) ** 2, 0, 1)
    gap = np.clip((d2 - d1) * 8, 0, 1)
    c = mix([0.25, 0.22, 0.18], [0.60, 0.56, 0.50], tone)
    c = mix(c, [0.45, 0.33, 0.22], tint * 0.6)
    c = mix([0.10, 0.08, 0.06], c, gap ** 0.6)
    save("pebbles", c, 0.9 - 0.35 * dome, dome * gap ** 0.3)


if __name__ == "__main__":
    for f in (bark, plaster, flagstone, rock, pebbles):
        f()
        print(f.__name__, "done")
