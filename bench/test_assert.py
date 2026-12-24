#!/usr/bin/env python3
"""assert and what it asks of parts: grounded, connected, clearance, swing_clear, slide_clear,
section_loops, section_area, size_x/y/z. Distances of random boxes are compared with a search.

Usage: BOB=path/to/bob python3 bench/test_assert.py [seeds]"""
import json, math, os, random, subprocess, sys

BOB = os.environ.get("BOB", "bob")
bad = 0


def run(script):
    r = subprocess.run([BOB, "eval", "--json", "-"], input=script, capture_output=True, text=True, timeout=120)
    if r.returncode < 0:
        return {"ok": False, "error": "crash %d" % r.returncode}
    return json.loads(r.stdout.strip().splitlines()[-1])


def check(ok, what):
    global bad
    if not ok:
        bad += 1
        print("FAIL", what)


PARTS = """a = box(1, 1, 1)
b = box(1, 1, 1, at=(2, 0, 0))
c = box(1, 1, 1, at=(1, 0, 0))
ring = cyl(2, 1, segs=64) | cut(cyl(1, 2, segs=64))
"""
HOLD = """grounded(a, z=-0.5)
not grounded(a)
volume(a) == 1
0.1 + 0.2 == 0.3
1 != 1.00001
size_x(a) + size_y(a) + size_z(ring) == 3
connected(a)
not connected(a | add(b))
clearance(a, b) == 1
clearance(a, c) == 0
clearance(a, box(1, 1, 1, at=(0.5, 0, 0))) < 0
clearance(a, box(0.1, 0.1, 0.1)) < 0
clearance(box(10, 1, 1), box(1, 10, 1)) < 0
clearance(box(10, 1, 1), box(1, 10, 1, at=(0, 0, 2))) == 1
section_loops(ring, 0) == 2
section_loops(a, 3) == 0
section_area(a, 0.1) == 1
swing_clear(a, b, origin=(0, 0, 0), axis=z, deg=90)
not swing_clear(a, c, origin=(0, 0, 0), axis=z, deg=90)
abs(swing_clear(a, b) - 0.792893) < 0.0001
slide_clear(a, b, dir=x, dist=0.5) == 0.5
not slide_clear(a, b, dir=x, dist=2)
slide_clear(a, b, dir=-x, dist=5)
slide_clear(moving=a, obstacle=b, dir=(0, 1, 0), distance=3, steps=6)
not slide_clear(a, box(1, 1, 1, at=(-1.05, 0, 0)), dist=1, tol=0.1)
slide_clear(a, box(1, 1, 1, at=(-1.05, 0, 0)), dist=1)
"a" == "a\"""".split("\n")
for h in HOLD:
    # The other way round, it must fail and say so.
    j = run(PARTS + "assert %s" % h)
    check(j["ok"], "assert %s: %s" % (h, j.get("error")))
    if h.startswith("0.1"):
        continue  # only assert itself takes 0.1 + 0.2 for 0.3
    j = run(PARTS + 'assert not (%s), "as it is"' % h)
    check(not j["ok"] and "assert: as it is" in j["error"] and "5" in j["error"], "assert not (%s): %s" % (h, j.get("error")))

j = run(PARTS + 'assert volume(a) > 2, "too small"')
check(not j["ok"] and "too small" in j["error"] and "1 > 2" in j["error"], j)
j = run(PARTS + "assert connected(a)\nassert clearance(b, c) == 0")
check(j["ok"] and set(j["parts"]) == {"a", "b", "c", "ring"}, "what is only measured stays: %s" % j)
for s, say in [("assert", "expected"), ("assert connected()", "part"), ("assert swing_clear(a, b, axis=q)", "axis"), ("assert slide_clear(a, b, dist=1/0)", "zero"),
               ("assert slide_clear(a, b, tol=-1)", "tol"), ("assert size_x(3)", "part")]:
    j = run(PARTS + s)
    check(not j["ok"] and say in j["error"], "%s: %s" % (s, j.get("error")))


# Two turned boxes: their distance by projecting back and forth between the two.
def turn(p, r, back=False):
    for k in ([2, 1, 0] if back else [0, 1, 2]):
        a = math.radians(-r[k] if back else r[k])
        i, j = (k + 1) % 3, (k + 2) % 3
        p = list(p)
        p[i], p[j] = p[i] * math.cos(a) - p[j] * math.sin(a), p[i] * math.sin(a) + p[j] * math.cos(a)
    return p


def onto(p, box):
    size, r, at = box
    q = turn([x - y for x, y in zip(p, at)], r, True)
    q = [max(-s / 2, min(s / 2, x)) for x, s in zip(q, size)]
    return [x + y for x, y in zip(turn(q, r), at)]


for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 40):
    r = random.Random(seed)
    boxes = [([r.choice([0.2, 1, 4]) for _ in range(3)], [r.randint(-90, 90) for _ in range(3)], [r.uniform(-2, 2) * k for _ in range(3)]) for k in (0, 1)]
    p = boxes[0][2]
    for _ in range(20000):
        q = onto(p, boxes[1])
        p, last = onto(q, boxes[0]), p
        if math.dist(p, last) < 1e-13:
            break
    d = math.dist(p, q)
    e = ["box(%r, %r, %r) | rot(%r, %r, %r) | move(%r, %r, %r)" % (*s, *t, *at) for s, t, at in boxes]
    j = run("a = %s\nb = %s\nx = clearance(a, b)\nprint(x)" % tuple(e))
    got = float(j["log"][-1]) if j["ok"] else math.nan
    check(abs(max(got, 0) - d) < 2e-4 + 1e-3 * d, "seed %d: %s, not %.6f" % (seed, got, d))

print("ok" if not bad else "%d failed" % bad)
sys.exit(1 if bad else 0)
