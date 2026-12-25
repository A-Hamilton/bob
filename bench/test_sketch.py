#!/usr/bin/env python3
"""2D sketches: shapes, corners, offsets and booleans against formulas, and random ones against each other.

Run with BOB=/path/to/bob python3 bench/test_sketch.py [seeds].
"""
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

BOB = os.environ.get("BOB", str(Path(__file__).resolve().parents[1] / "bazel-bin/bob"))
bad = 0


def run(script):
    r = subprocess.run([BOB, "eval", "--json", "-"], input=script, capture_output=True, text=True, timeout=60)
    if r.returncode < 0:
        return {"ok": False, "error": "crash %d" % r.returncode}
    return json.loads(r.stdout.strip().splitlines()[-1])


def check(ok, what):
    global bad
    if not ok:
        bad += 1
        print("FAIL", what)


def ngon(n, r):
    return n * r * r * math.sin(2 * math.pi / n) / 2


# A sketch and its area; the volume of a prism 1 high is the same number.
c8, c32 = ngon(8, 1), ngon(32, 1)
round_corner = 1 - ngon(32, 1) / 4
AREAS = [
    ("rect2d(4, 2)", 8),
    ("rect2d(w=4, h=2, r=0.5)", 8 - 4 * 0.25 * round_corner),
    ("circle2d(1)", c32),
    ("circle2d(d=2, at=(5, 0), segs=8)", c8),
    ("ellipse2d(2, 1, segs=8)", 2 * c8),
    ("slot2d(6, 2)", 8 + c32),
    ("slot2d(2, 2)", c32),
    ("regpoly2d(6, 1, rot=10)", ngon(6, 1)),
    ("rect2d(4, 4) | fillet2d(1, segs=8)", 16 - 4 * round_corner),
    ("rect2d(4, 4) | chamfer2d(1)", 14),
    ("[(0, 0), (4, 0), (4, 4), (2, 2), (0, 4)] | chamfer2d(0)", 12),
    ("rect2d(4, 4) | offset2d(1)", 36),
    ("rect2d(4, 4) | offset2d(-1)", 4),
    ('rect2d(4, 4) | offset2d(1, join="round", segs=8)', 32 + c32),
    ("offset2d([(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)], 0.5)", 12 + 16 * 0.5 + 4 * 0.25),
    ("rect2d(4, 4) | cut2d(rect2d(2, 2))", 12),
    ("rect2d(4, 4) | cut2d(rect2d(2, 2)) | union2d(rect2d(1, 1))", 13),
    ("rect2d(4, 4) | cut2d(rect2d(9, 1))", 12),
    ("rect2d(2, 2) | union2d(rect2d(2, 2, at=(2, 0)))", 8),
    ("rect2d(2, 2) | union2d(rect2d(2, 2, at=(1, 1)))", 7),
    ("rect2d(2, 2) | union2d(rect2d(2, 2, at=(2, 2)))", 8),
    ("rect2d(2, 2) | intersect2d(rect2d(2, 2, at=(1, 1)))", 1),
    ("[rect2d(4, 4), rect2d(3, 3), rect2d(2, 2), rect2d(1, 1)]", 16 - 9 + 4 - 1),
    ("[(0, 0), (0, 1), (1, 1), (1, 0)]", 1),
]
j = run("\n".join("p%d = extrude2d(%s, 0, 1)" % (i, s) for i, (s, _) in enumerate(AREAS)))
check(j.get("ok"), j.get("error"))
for i, (s, want) in enumerate(AREAS):
    p = j.get("parts", {}).get("p%d" % i, {})
    check(p.get("watertight") and abs(p["volume"] - want) < 1e-3 * want, "%s: area %s, not %.5f" % (s, p.get("volume"), want))

# What cannot be is an error that names the function.
for s in ["rect2d(0, 1)", "rect2d(1, -1)", "circle2d(-1)", "slot2d(1, 2)", "regpoly2d(2, 1)", "regpoly2d(5.5, 1)", "circle2d(1, segs=1e999)",
          "rect2d(1, 1) | fillet2d(-1)", "rect2d(1, 1) | chamfer2d(-1)", "rect2d(1, 1) | offset2d(-1)", 'rect2d(1, 1) | offset2d(1, join="x")',
          "rect2d(1, 1) | cut2d(rect2d(2, 2))", "rect2d(1, 1) | intersect2d(rect2d(1, 1, at=(5, 5)))", "rect2d(1, 1) | union2d(5)",
          "circle2d(1e999)", "cut2d(rect2d(1, 1))", "[] | offset2d(1)", "fillet2d([(0, 0), (1, 1)], 0.1)"]:
    j = run("p = %s" % s)
    check(not j["ok"] and ("2d" in j["error"] or "join" in j["error"]), "%s: %s" % (s, j.get("error", "no error")))


# Random loops on a coarse grid, so that points, sides and corners often meet: what a and b have in
# common, together and apart must add up, and nothing may leak.
def loop(r):
    k = r.random()
    at = "at=(%g, %g)" % (r.randint(-3, 3), r.randint(-3, 3))
    if k < 0.3:
        return "rect2d(%d, %d, %s)" % (r.randint(1, 5), r.randint(1, 5), at)
    if k < 0.5:
        return "circle2d(%g, %s, segs=%d)" % (r.choice([1, 2, 2.5]), at, r.choice([4, 6, 8, 32]))
    if k < 0.6:
        return "slot2d(%d, 1, %s, segs=4)" % (r.randint(1, 6), at)
    n = r.randint(3, 9)
    ps = [(r.randint(1, 4), 2 * math.pi * i / n) for i in range(n)]
    snap = round if k < 0.8 else (lambda v: v)
    ps = [(snap(d * math.cos(t)), snap(d * math.sin(t))) for d, t in ps]
    ps = [p for i, p in enumerate(ps) if p != ps[i - 1]]
    return "[%s]" % ", ".join("(%.17g, %.17g)" % p for p in ps) if len(ps) > 2 else "rect2d(1, 1)"


def grown(r):
    return " | offset2d(%g%s)" % (r.choice([0.25, 0.5, 1, -0.25]), r.choice(["", ', join="round"'])) if r.random() < 0.3 else ""


def volume(expr):
    j = run("p = extrude2d(%s, 0, 1)" % expr)
    if not j["ok"]:
        check("2d: " in j["error"], "%s: %s" % (expr, j["error"]))
        return 0.0
    p = j["parts"]["p"]
    check(p["watertight"], "%s leaks" % expr)
    return p["volume"]


# A point a hair off a side must not change what an offset makes of the outline, at any scale.
def pairs(rows):
    text = "".join("%s%d = extrude2d([%s] | offset2d(%.17g, join=%s), 0, 1)\n" % (n, i, ", ".join("(%.17g, %.17g)" % p for p in ps), d, join)
                   for i, (plain, bent, d, join) in enumerate(rows) for n, ps in (("a", plain), ("b", bent)))
    j = run('units("m")\n%sprint(%s)' % (text, ", ".join("volume(%s%d)" % (n, i) for i in range(len(rows)) for n in "ab")))
    check(j["ok"], j.get("error"))
    v = [float(x) for x in j["log"][-1].split()] if j["ok"] else []
    for i, (a, b, row) in enumerate(zip(v[::2], v[1::2], rows)):
        pa, pb = j["parts"]["a%d" % i], j["parts"]["b%d" % i]
        same = pb["watertight"] and pa.get("components") == pb.get("components")
        check(same and abs(a - b) < 2e-3 * a, "a bent side: %s: areas %g and %g, pieces %s and %s" % (row, a, b, pa.get("components", 1), pb.get("components", 1)))


strip, corner = [(0, 0), (0.05, 0), (0.05, 1), (0, 1)], [(-1.516, -0.191), (-1.497, -0.16), (-1.486, -0.142), (-0.783, 0.14)]
bent = []
for scale in (0.001, 0.1, 1, 30, 1000):
    for join in ("miter", "round"):
        for plain, more in ((strip, [strip[0], (0.025, 0.00001)] + strip[1:]), (corner, corner[:1] + [(-1.5065, -0.1755)] + corner[1:])):
            bent.append([[(x * scale, y * scale) for x, y in ps] for ps in (plain, more)] + [0.13 * scale, join])
r = random.Random(3)
for i in range(200):
    n, scale = r.randint(4, 9), 10 ** r.uniform(-3, 3)
    ps = [(q * math.cos(t), q * math.sin(t)) for t in (2 * math.pi * k / n for k in range(n)) for q in [scale * r.uniform(0.7, 1.4)]]
    k, f, e = r.randrange(n), r.uniform(0.1, 0.9), r.choice([1e-7, 1e-6, 1e-5, 1e-4, -1e-5])
    (x, y), (u, v) = ps[k], ps[(k + 1) % n]
    more = ps[:k + 1] + [(x + (u - x) * f - (v - y) * e, y + (v - y) * f + (u - x) * e)] + ps[k + 1:]
    bent.append([ps, more, scale * r.choice([0.01, 0.13, 0.5, -0.13]), r.choice(["miter", "round"])])
pairs(bent)

for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 60):
    r = random.Random(seed)
    a, b = "(%s%s)" % (loop(r), grown(r)), "(%s%s)" % (loop(r), grown(r))
    if r.random() < 0.3:
        a = "(%s | %s(%s))" % (a, r.choice(["cut2d", "union2d"]), loop(r))
    va, vb = volume(a + " | union2d(%s)" % a), volume(b + " | union2d(%s)" % b)
    if va == 0 or vb == 0:
        continue
    both, one, less, more = (volume("%s | %s(%s)" % t) for t in [(a, "intersect2d", b), (a, "union2d", b), (a, "cut2d", b), (b, "cut2d", a)])
    size = 1e-3 * (va + vb)
    check(abs(both + one - va - vb) < size and abs(less + both - va) < size and abs(more + both - vb) < size,
          "seed %d: a = %s; b = %s: %s" % (seed, a, b, [va, vb, both, one, less, more]))

print("ok" if not bad else "%d failed" % bad)
sys.exit(1 if bad else 0)
