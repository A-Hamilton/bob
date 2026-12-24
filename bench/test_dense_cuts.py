"""Random holes, pockets and blocks on parts of 4,096 faces and more, against what they must give.

boolean_near() works on parts of that size only, and none of the other random tests makes one. A hole
closed by a lid of 1e-6 is watertight and has the right volume to six digits: only the number of
tunnels tells. Here it is known, as the tools stand apart from each other: one for each hole that goes
through. Tools end flush with the part, in it or beyond it, and part and tools are turned together.

SEEDS=0:400 python3 bench/test_dense_cuts.py    # more of them
"""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")
SEEDS = range(*map(int, os.environ.get("SEEDS", "0:40").split(":")))
TURNS = ["", "", " | rot(90,0,0)", " | rot(0,90,0)", " | rot(0,0,90)", " | rot(180,0,0)", " | rot(90,0,0) | rot(0,0,90)", " | rot(0,0,37)", " | rot(20,30,40)"]
AREA = lambda n, r: n / 2 * math.sin(2 * math.pi / n) * r * r


def scene(seed):
    """A script with the part d, its volume and its number of tunnels."""
    r = random.Random(seed)
    turn, h = r.choice(TURNS), r.choice([0.2, 0.25, 0.1])
    if r.random() < 0.6:
        base, volume, tunnels = f"cyl(1, {h}, segs=4096)", AREA(4096, 1) * h, 0
        spots = [(0.12 * i, 0.12 * j) for i in range(-7, 8) for j in range(-7, 8) if math.hypot(i, j) < 7.7]
    else:
        # The rim between two circles, with room for one row of tools.
        base, volume, tunnels = f"cyl(1, {h}, segs=2048) | cut(cyl(0.7, 1, segs=2048))", (AREA(2048, 1) - AREA(2048, 0.7)) * h, 1
        spots = [(0.85 * math.cos(a / 6), 0.85 * math.sin(a / 6)) for a in range(37)]
    r.shuffle(spots)
    cuts, blocks = [], []
    for x, y in spots[: r.choice([1, 3, 10, 25])]:
        kind = r.choice(["flush", "flush", "top", "bottom", "beyond", "pocket", "blind", "block"])
        if r.random() < 0.7:
            w, d = r.choice([0.02, 0.05]), r.choice([0.02, 0.06])
            tool, area = "box(%r, %r, {t!r}, at=(%r, %r, {z!r}))" % (w, d, x, y), w * d
        else:
            n = r.choice([6, 12, 32])
            tool, area = "cyl(0.03, {t!r}, segs=%d, at=(%r, %r, {z!r}))" % (n, x, y), AREA(n, 0.03)
        lo, hi = {"flush": (-h / 2, h / 2), "top": (-h, h / 2), "bottom": (-h / 2, h), "beyond": (-h, h), "pocket": (0, h / 2), "blind": (0, h), "block": (h / 2, h)}[kind]
        tool = tool.format(t=hi - lo, z=(lo + hi) / 2) + turn
        if kind == "block":
            blocks.append(f" | add({tool})")
            volume += area * h / 2
        else:
            cuts.append(tool)
            volume -= area * (h / 2 if kind in ("pocket", "blind") else h)
            tunnels += kind not in ("pocket", "blind")
    text = f"_b = {base}{turn}\nd = _b" + "".join(blocks)
    if cuts:
        text += f" | cut([{', '.join(cuts)}])" if r.random() < 0.5 else "".join(f" | cut({c})" for c in cuts)
    return text + "\n", volume, tunnels


class DenseCuts(unittest.TestCase):
    def test_random_tools(self):
        for seed in SEEDS:
            text, volume, tunnels = scene(seed)
            with self.subTest(seed=seed):
                out = subprocess.run([BOB, "eval", "--json", "--full", "-"], input=text, text=True, capture_output=True, timeout=120)
                p = json.loads(out.stdout)["parts"]["d"]
                self.assertTrue(p["watertight"], text)
                self.assertEqual((p["components"], p["genus"]), (1, tunnels), text)
                self.assertAlmostEqual(p["volume"], volume, places=8, msg=text)


if __name__ == "__main__":
    unittest.main()
