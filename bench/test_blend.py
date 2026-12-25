#!/usr/bin/env python3
"""smooth_add, smooth_cut and smooth_intersect: volumes against the same blend of distance formulas, and
random parts, which must come out closed or as a clear error.

Run with BOB=/path/to/bob python3 bench/test_blend.py [seeds].
"""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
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


def smin(a, b, r):
    k = 2 * r
    g = max(k - abs(a - b), 0)
    return min(a, b) - g * g / (4 * k)


def box(x, y, z, s):
    q = [abs(v) - s for v in (x, y, z)]
    return math.hypot(*(max(v, 0) for v in q)) + min(max(q), 0)


def ball(x, y, z):
    return math.hypot(x, y, z - 1) - 0.8


def want(sign_a, sign_b, sign, r, h=0.05):
    """The volume of a box of side 2 blended with a ball, which goes round z: a quarter is enough."""
    v, n = 0.0, int(1.6 / h)
    for i in range(n):
        for j in range(n):
            for k in range(int(3.4 / h)):
                p = ((i + 0.5) * h, (j + 0.5) * h, (k + 0.5) * h - 1.4)
                v += min(max(0.5 - sign * smin(sign_a * box(*p, 1), sign_b * ball(*p), r) / h, 0), 1)
    return 4 * v * h ** 3


for op, signs in [("add", (1, 1, 1)), ("cut", (-1, 1, -1)), ("intersect", (-1, -1, -1))]:
    for r in (0.2, 0.4):
        j = run("a = box(2, 2, 2) | smooth_%s(sphere(0.8, segs=96, rings=48, at=(0, 0, 1)), %g, voxel_size=0.04)" % (op, r))
        p, w = j["parts"]["a"], want(*signs, r)
        check(p["watertight"] and abs(p["volume"] - w) < 0.012 * w, "smooth_%s r=%g: volume %s, not %.4f" % (op, r, p["volume"], w))

# How far the corners and the middles of the faces are from the blend, with the size of the grid left to
# the program. Sculta 0.5.0 has 0.0011, 0.0004 and 0.0021 on average with about as many faces.
with tempfile.TemporaryDirectory() as d:
    for op, signs, most in [("add", (1, 1, 1), 0.0015), ("cut", (-1, 1, -1), 0.0015), ("intersect", (-1, -1, -1), 0.0035)]:
        f = os.path.join(d, "a.obj")
        subprocess.run([BOB, "eval", "-", "--out", f], input="a = box(2, 2, 2) | smooth_%s(sphere(0.8, segs=96, rings=48, at=(0, 0, 1)), 0.3)" % op, capture_output=True, text=True, timeout=60)
        vs, off = [], []
        for line in open(f):
            w = line.split()
            if w and w[0] == "v":
                vs.append([float(x) for x in w[1:4]])
            if w and w[0] == "f":
                ps = [vs[int(x.split("/")[0]) - 1] for x in w[1:]]
                for p in [ps[0], [sum(x) / len(ps) for x in zip(*ps)]]:
                    off.append(abs(signs[2] * smin(signs[0] * box(*p, 1), signs[1] * ball(*p), 0.3)))
        check(off and sum(off) / len(off) < most and max(off) < 0.05, "smooth_%s: %.4f off on average, %.4f at most" % (op, sum(off) / len(off), max(off)))

for s in ["box(1, 1, 1) | smooth_add(box(1, 1, 1), 0)", "box(1, 1, 1) | smooth_add(box(1, 1, 1), -1)", "box(1, 1, 1) | smooth_add(5)",
          "box(1, 1, 1) | smooth_cut(box(3, 3, 3), 0.1)", "box(1, 1, 1) | smooth_intersect(box(1, 1, 1, at=(9, 0, 0)), 0.1)",
          "box(1, 1, 1) | smooth_add(box(1, 1, 1), 0.1, voxel_size=-1)", "smooth_add(box(1, 1, 1))", "box(1, 1, 1) | smooth_add(box(1, 1, 1), 1e999)"]:
    j = run("p = " + s)
    check(not j["ok"] and "smooth" in j["error"], "%s: %s" % (s, j.get("error", "no error")))

for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 20):
    r = random.Random(seed)

    def part():
        s = r.choice(["box(%g, %g, %g)" % tuple(r.choice([0.1, 0.5, 1, 2]) for _ in range(3)), "sphere(%g, segs=12)" % r.uniform(0.2, 1),
                      "cyl(%g, %g)" % (r.uniform(0.1, 1), r.uniform(0.1, 3)), "torus(1, 0.2)", "pipe(1, 0.8, 1)", "plane(1, 1)"])
        return "%s | rot(%d, %d, 0) | move(%g, %g, %g)" % (s, r.choice([0, 30, 90]), r.choice([0, 45]), *(r.choice([0, 0.5, r.uniform(-1, 1)]) for _ in range(3)))
    s = "a = %s\nb = %s\nc = a | smooth_%s(b, %g%s)" % (part(), part(), r.choice(["add", "cut", "intersect"]), r.choice([0.01, 0.1, 0.5, 3]),
                                                       r.choice(["", ", voxel_size=0.05", ", voxel_size=1"]))
    j = run(s)
    check(j["parts"]["c"]["watertight"] and j["parts"]["c"]["volume"] > 0 if j["ok"] else "smooth" in j["error"], "seed %d: %s: %s" % (seed, s, j.get("error", "leaks")))

# A voxel size finer than it can be is said, as remesh does.
for op in ("add", "cut", "intersect"):
    for size, fine in ((0, False), (0.05, False), (0.001, True)):
        j = run("a = box(1) | smooth_%s(sphere(0.6), 0.1, voxel_size=%g, at=(0.5, 0, 0.5))" % (op, size))
        check(j["ok"] and ("voxel_size is too fine" in " ".join(j.get("warnings", []))) == fine, "smooth_%s, voxel_size %g: %s" % (op, size, j.get("warnings")))

print("ok" if not bad else "%d failed" % bad)
sys.exit(1 if bad else 0)
