"""Cuts and adds in a row on one part. Bob gathers them and does those that are apart in one step;
what comes out must be what one after the other gives.

Reading the part between two steps (`_v = volume(p)`) makes Bob do the steps so far, so the same
script with such lines is the one by one result. REFERENCE=path takes another Bob for that side.

SEEDS=0:600 python3 bench/test_chains.py    # more of them
"""
import json
import os
from pathlib import Path
import random
import subprocess
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")
REFERENCE = os.environ.get("REFERENCE", BOB)
SEEDS = range(*map(int, os.environ.get("SEEDS", "0:60").split(":")))


def run(text, *args, bob=BOB):
    r = subprocess.run([bob, "eval", "--full", *args, "-"], input=text, capture_output=True, text=True, timeout=60)
    return json.loads(r.stdout)


def tool(r, x, y, scattered):
    """A tool near (x, y), through the plate, into it, on it, or beside it."""
    z = r.choice([0, 0, 0.5, -0.5, 0.3, 0.75])
    size = r.choice([0.2, 0.35, 0.5] if scattered else [0.5, 0.9, 1.4])
    segs = r.choice([6, 12, 24])
    kind = r.choice(["box", "cyl", "cyl", "sphere", "turned"])
    at = f"at=({x:g}, {y:g}, {z:g})"
    if kind == "box":
        return f"box({size:g}, {size * r.choice([1, 0.5]):g}, {r.choice([0.5, 1, 2]):g}, {at})"
    if kind == "cyl":
        return f"cyl({size / 2:g}, {r.choice([0.5, 1, 2]):g}, segs={segs}, {at})"
    if kind == "sphere":
        return f"sphere({size / 2:g}, segs={segs}, rings={segs // 2}, {at})"
    return f"box({size:g}, {size / 2:g}, 1.5, {at}, rot=(0, 0, {r.choice([15, 30, 45, 71])}))"


def scene(seed):
    """The steps of a chain, as lines on p. Half of them have their tools apart, the others anywhere."""
    r = random.Random(seed)
    scattered = r.random() < 0.5
    grid = [(x * 0.75 - 2.25, y * 0.75 - 2.25) for x in range(7) for y in range(7)]
    r.shuffle(grid)
    steps = []
    adds = r.choice([0, 0.2, 0.5, 1])
    for i in range(r.choice([2, 3, 6, 12])):
        spots = []
        for _ in range(r.choice([1, 1, 1, 3])):
            spots.append(grid.pop() if scattered else (r.randrange(-24, 25) / 8, r.randrange(-24, 25) / 8))
        tools = ", ".join(tool(r, x, y, scattered) for x, y in spots)
        steps.append(f"{'add' if r.random() < adds else 'cut'}([{tools}])")
    base = r.choice(["box(6, 6, 1)", "box(6, 6, 1)", "cyl(3, 1, segs=48)", "box(6, 6, 1) | cut(box(2, 2, 3))"])
    return base, steps


class Chains(unittest.TestCase):
    def same(self, got, want, label):
        self.assertEqual(got["ok"], want["ok"], label)
        self.assertEqual(got["warnings"], want["warnings"], label)
        a, b = got["parts"], want["parts"]
        self.assertEqual(list(a), list(b), label)
        for n in a:
            for k in ("watertight", "components", "genus", "material", "boundary_edges", "non_manifold_edges"):
                self.assertEqual(a[n].get(k), b[n].get(k), f"{label} {n} {k}")
            for k in ("volume", "surface_area"):
                self.assertAlmostEqual(a[n][k], b[n][k], delta=1e-6 * (1 + abs(b[n][k])), msg=f"{label} {n} {k}")
            for k in ("bbox_min", "bbox_max"):
                for x, y in zip(a[n][k], b[n][k]):
                    self.assertAlmostEqual(x, y, delta=1e-5, msg=f"{label} {n} {k}")
            self.assertLess(a[n]["faces"], b[n]["faces"] * 2 + 12, f"{label} {n} faces")

    def test_random_chains(self):
        faces = [0, 0]
        for seed in SEEDS:
            base, steps = scene(seed)
            lines = [f"p = p | {s}" for s in steps]
            want = run("\n".join([f"p = {base}"] + [x + f"\n_v{i} = volume(p)" for i, x in enumerate(lines)]), "--no-strict", bob=REFERENCE)
            with self.subTest(seed=seed):
                # On lines of their own, with room for the lines that read p, then as one pipe.
                self.same(run("\n".join([f"p = {base}"] + [x + "\n" for x in lines]), "--no-strict"), want, "lines")
                got = run(f"p = {base} | " + " | ".join(steps), "--no-strict")
                got["warnings"] = want["warnings"]
                self.same(got, want, "pipe")
                faces = [faces[0] + got["parts"]["p"]["faces"], faces[1] + want["parts"]["p"]["faces"]]
        # One part or another can have more faces than one by one, all together no more.
        self.assertLessEqual(faces[0], faces[1] * 1.02, faces)

    def test_reading_between(self):
        """Whatever reads the part finds the steps before it done, and only those."""
        hole = lambda i: f"p = p | cut(box(0.5, 0.5, 2, at=({i - 2}, 0, 0)))\n"
        start = "p = box(8, 8, 1)\n" + hole(0) + hole(1)
        for text, want in [
            ("q = volume(p)", 63.5), ("q = volume(p | move(1, 2, 3))", 63.5), ("_q = p | move(9, 0, 0)\nq = volume(_q)", 63.5),
            ("_q = p\nq = volume(_q)", 63.5), ("_q = p | cut(box(0.5, 0.5, 2, at=(3, 3, 0)))\nq = volume(_q)", 63.25),
            ("q = 1 if volume(p) < 63.6 else 2", 1), ("q = sum([volume(p) for i in range(2)])", 127),
            ("def f(x) = volume(p) + x\nq = f(1)", 64.5), ("def f(p) = volume(p) + 1\nq = f(p)", 64.5),
            ("_p = [p, p]\nq = volume(_p[1])", 63.5), ("clearance(p, box(1, 1, 1, at=(5, 0, 0)))\nq = volume(p)", 63.5),
            ("_b = bbox(p)\nq = _b[1][0]", 4),
            ("p = p | cut(cyl(volume(p) / 635, 3, segs=4, at=(3, 3, 0)))\nq = volume(p)", 63.48),
            ("p = p | cut(box(1, 1, 1, at=(0, 0, volume(p)))) | cut(box(1, 1, 2, at=(3, 3, 0)))\nq = volume(p)", 62.5),
        ]:
            with self.subTest(text=text):
                got = run(start + text + "\n" + hole(2) + hole(3) + "print(q)\nprint(volume(p))")
                self.assertTrue(got["ok"], got)
                log = [x for x in " ".join(got["log"]).split() if x[0].isdigit()][-2:]
                self.assertAlmostEqual(float(log[0]), want, places=6)
                self.assertAlmostEqual(float(log[1]), 63 - (63.5 - want if "\nq = volume(p)" in text else 0), places=6)

    def test_functions_that_read_the_part(self):
        """A function in the tools can read the part too."""
        got = run("def d() = volume(p)\np = box(4, 4, 1)\np = p | cut(box(1, 1, 2))\np = p | cut(box(1, 1, d() / 15, at=(0, 0, 0.5)) | move(1.5, 0, 0))\nprint(volume(p))")
        self.assertAlmostEqual(float(got["log"][0]), 14.5, places=9)

    def test_other_lines_between(self):
        """Lines on other parts do not end a chain, and have chains of their own."""
        got = run("p = box(4, 4, 1)\np = p | cut(box(1, 1, 2, at=(-1, 0, 0)))\nq = box(4, 4, 2, at=(9, 0, 0))\n"
                  "q = q | cut(box(1, 1, 3, at=(9, 1, 0)))\np = p | cut(box(1, 1, 2, at=(1, 0, 0)))\nq = q | cut(box(1, 1, 3, at=(9, -1, 0)))\n_r = q\n")
        self.assertEqual(list(got["parts"]), ["p", "q"])
        self.assertAlmostEqual(got["parts"]["p"]["volume"], 14)
        self.assertAlmostEqual(got["parts"]["q"]["volume"], 28)

    def test_set_and_frames(self):
        text = "n = 1\np = box(8, 8, 1)\n" + "".join(f"p = p | cut(box(0.5, 0.5, n, at=({i} + t, 0, 0.5)))\n" for i in range(-2, 3)) + "print(volume(p))\n"
        self.assertAlmostEqual(run(text)["parts"]["p"]["volume"], 64 - 5 * 0.125)
        self.assertAlmostEqual(run(text, "--set", "n=2")["parts"]["p"]["volume"], 64 - 5 * 0.25)
        self.assertAlmostEqual(run(text, "--frames", "3", "--fps", "1")["parts"]["p"]["volume"], 64 - 5 * 0.125)

    def test_order_matters(self):
        """A step that reaches into an earlier one of the other kind stays after it."""
        a, b = "box(1, 1, 2)", "box(1, 1, 1)"
        for steps, want in [([f"cut({a})", f"add({b})"], 16), ([f"add({a})", f"cut({a})"], 15), ([f"cut({a})", f"add({b})", "cut(box(0.5, 0.5, 2))"], 15.75),
                            ([f"add({a})", f"cut({b})", "cut(box(1, 1, 2, at=(1, 0, 0)))"], 15), (["cut(box(1, 1, 2))", "cut(box(1, 1, 2, at=(1, 0, 0)))"], 14),
                            (["add(box(1, 1, 1, at=(0, 0, 1)))", "add(box(1, 1, 1, at=(1, 0, 1)))", "cut(box(2, 0.5, 0.5, at=(0.5, 0, 1)))"], 17.5)]:
            for text in ("p = box(4, 4, 1) | " + " | ".join(steps), "\n".join(["p = box(4, 4, 1)"] + ["p = p | " + s for s in steps])):
                with self.subTest(text=text):
                    got = run(text)["parts"]["p"]
                    self.assertAlmostEqual(got["volume"], want, places=6)
                    self.assertTrue(got["watertight"])

    def test_errors_and_warnings(self):
        head = "p = box(4, 4, 1)\np = p | cut(cyl(0.2, 3, at=(1, 0, 0)))\n"
        for line, want in [("p = p | cut(cyl(0.2, 3, wrong=1))", "line 3 col 13: "), ("p = p | cut(cyl(-1, 3))", "line 3 col 13: "),
                           ("p = p | cut(5)", "line 3 col 9: "), ("p = p | cut(nothing)", "line 3 col 9: "), ("p = p | cut(cyl(0.2, 3), at=7)", "line 3 col 9: ")]:
            with self.subTest(line=line):
                alone, chain = run("p = box(4, 4, 1)\n_v = volume(p)\n" + line), run(head + line + "\np = p | cut(box(0.1, 0.1, 3))")
                self.assertFalse(chain["ok"])
                self.assertEqual(chain["error"], alone["error"])
                self.assertIn(want, chain["error"])
        got = run(head + "p = p | cut(cyl(0.2, 3, at=(9, 0, 0)))\np = p | add(box(1, at=(0, 0, 5)))\np = p | cut(cyl(0.2, 3, at=(-1, 0, 0)))")
        self.assertEqual(got["warnings"], ["line 3: cut misses the part", "line 4: p is 2 separate pieces: what was added near (0.000, 0.000, 5.000) does not touch the rest"])
        # In an added boss, beside the part as it was.
        self.assertEqual(run("p = box(4, 4, 1) | add(box(1, 1, 3, at=(0, 0, 2))) | cut(box(0.5, 2, 0.5, at=(0, 0, 3)))")["warnings"], [])

    def test_materials(self):
        got = run('p = box(4, 4, 1) | mat("red", color=(1, 0, 0))\np = p | add(box(1, 1, 1, at=(1, 0, 1)) | mat("blue", color=(0, 0, 1)))\n'
                  "p = p | cut(box(1, 1, 3, at=(-1, 0, 0)))\np = p | add(box(1, 1, 1, at=(1, 1.5, 1)))")
        self.assertEqual(got["parts"]["p"]["material"], "red")
        self.assertEqual(got["warnings"], ['line 2: add: mat "blue" lost, the union keeps "red"'])


if __name__ == "__main__":
    unittest.main()
