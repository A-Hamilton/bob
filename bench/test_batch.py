#!/usr/bin/env python3
"""Batch runs and --set: `bob eval a.pipe b.pipe --out-dir DIR`, `--variant`, `--set name=value`.

A batch must give each script the same GLB and the same report as a run of its own, one JSON
line each, and go on past a failing script.

  BOB=bazel-bin/bob python3 bench/test_batch.py
"""
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOB = os.path.abspath(os.environ.get("BOB", os.path.join(ROOT, "bazel-bin", "bob")))
FAILS = []

TABLE = """w = 1.2
h = 0.72
top = "walnut"
_leg = cyl(0.03, h, z0=0)
table = box(w, 0.8, 0.04, z0=h) | add(_leg, at=[(x, y, 0) for x in (-w/2+0.1, w/2-0.1) for y in (-0.3, 0.3)])
  | mat(top)
"""


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        FAILS.append(what)


def bob(*args, stdin=None):
    r = subprocess.run([BOB, *args], input=stdin, capture_output=True, text=True, cwd=ROOT, timeout=300)
    return r.returncode, r.stdout, r.stderr


def report(line):
    """A JSON report without what differs between runs (time, file names, batch labels)."""
    j = json.loads(line)
    for k in ("elapsed_ms", "written", "script", "set"):
        j.pop(k, None)
    return j


def test_files_that_scripts_share(d):
    # What one script has read serves the next. A model that has been written to in between, and a picture that
    # could not be read, do not.
    def png(name, rows, cut=False):
        z = zlib.compress(b"".join(b"\0" + r for r in rows), 0)
        part = lambda tag, b: struct.pack(">I", len(b)) + tag + b + struct.pack(">I", zlib.crc32(tag + b))
        head = struct.pack(">IIBBBBB", len(rows[0]) // 3, len(rows), 8, 2, 0, 0, 0)
        z = part(b"IDAT", z[:20] if cut else z)
        with open(os.path.join(d, name), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", head) + z + part(b"IEND", b""))

    png("red.png", [bytes([200, 9, 9, 9, 200, 9] * 8)] * 16)
    png("cut.png", [bytes([200, 9, 9, 9, 200, 9] * 8)] * 16, True)
    end = "camera((3,-4,3),(0,0,0))\nrender(size=(24,16),spp=2)\n"
    made = os.path.join(d, "s", "made.obj")
    scripts = {
        "made": 'p = box(1) | mat("m",texture="red.png")\n' + end,
        "one": f'p = load("{made}") | mat("m",texture="red.png")\n' + end,
        "bad": 'p = box(1) | mat("m",texture="cut.png")\n' + end,
        "bad2": 'p = box(1) | mat("m",texture="cut.png")\n' + end,
        "two": f'p = load("{made}") | scale(1.5) | mat("m",texture="red.png")\n' + end,
    }
    paths = []
    for name, text in scripts.items():
        paths.append(os.path.join(d, name + ".pipe"))
        with open(paths[-1], "w") as f:
            f.write(text)
    for out in ("s", "t"):
        os.mkdir(os.path.join(d, out))
    eval_ = ["eval", "--ext", "obj", "--ext", "png", "--out-dir"]

    def run(out, *paths):
        r = subprocess.run([BOB, *eval_, out, *paths], capture_output=True, text=True, cwd=d, timeout=300)
        return [json.loads(x) for x in r.stdout.splitlines()] or [r.stderr]

    run(os.path.join(d, "s"), paths[0])
    together = run(os.path.join(d, "t"), *paths[1:])
    alone = [run(os.path.join(d, "s"), p)[0] for p in paths[1:]]
    check(len(together) == 4 and [r["ok"] for r in together] == [True, False, False, True]
          and "cut.png" in together[2]["error"], "batch: a picture that is cut short is an error each time")
    same = all(open(os.path.join(d, "s", f), "rb").read() == open(os.path.join(d, "t", f), "rb").read()
               for f in ("one.png", "one.obj", "two.png", "two.obj"))
    check(same and "cut.png" in str(alone[1]), "batch: files that scripts share give the same as runs of their own")
    with open(paths[0], "w") as f:
        f.write("p = box(3)\n")
    third = os.path.join(d, "third.pipe")
    with open(third, "w") as f:
        f.write(f'p = load("{made}")\n')
    for name in ("one", "two"):
        os.remove(os.path.join(d, "s", name + ".obj"))
    size = [r["parts"]["p"]["bbox_max"][0] for r in run(os.path.join(d, "s"), paths[1], paths[0], third)]
    check(size == [0.5, 1.5, 1.5], "batch: a model that the batch wrote anew is read again")


def test_frame_collision(d):
    # The still has the name of the second frame. Reject the later job
    # before writing even its GLB, and leave the next job runnable.
    paths = []
    for name, width, frames in [("cup", 32, 2), ("cup_0001", 16, 1), ("cup_0002", 24, 1)]:
        path = os.path.join(d, name + ".pipe")
        with open(path, "w") as f:
            f.write(f"render(size=({width},16),spp=1,frames={frames})\nb=box(1)\n")
        paths.append(path)
    for first, second in [(0, 1), (1, 0)]:
        out = tempfile.mkdtemp(dir=d)
        code, lines, _ = bob("eval", "--ext", "glb", "--ext", "png", "--out-dir", out,
                             paths[first], paths[second], paths[2])
        rows = list(map(json.loads, lines.splitlines()))
        check(code == 1 and [r["ok"] for r in rows] == [True, False, True]
              and "cup_0001.png" in rows[1].get("error", ""), "batch: a frame and a still cannot share a file")
        with open(os.path.join(out, "cup_0001.png"), "rb") as f:
            width = struct.unpack(">I", f.read(20)[16:20])[0]
        check(width == (32 if first == 0 else 16)
              and sorted(os.listdir(out)) == sorted(["cup_0001.png", "cup_0002.png", "cup_0002.glb"]
                                                    + (["cup.glb", "cup_0000.png"] if first == 0 else ["cup_0001.glb"])),
              "batch: first result survives, failed job writes nothing and next still succeeds")


def test_frame_case(d):
    # Two distinct scripts. Whether the still and frame zero share a file depends on the volume.
    paths = []
    for name, width, frames in [("chair", 32, 2), ("Chair_0000", 16, 1)]:
        path = os.path.join(d, name + ".pipe")
        with open(path, "w") as f:
            f.write(f"render(size=({width},16),spp=1,frames={frames})\nb=box(1)\n")
        paths.append(path)
    for order in (paths, paths[::-1]):
        out = tempfile.mkdtemp(dir=d)
        code, lines, _ = bob("eval", "--out-dir", out, "--ext", "png", *order)
        rows = list(map(json.loads, lines.splitlines()))
        if os.path.exists(os.path.join(out, "CHAIR_0000.png")):
            with open(os.path.join(out, "chair_0000.png"), "rb") as f:
                width = struct.unpack(">I", f.read(20)[16:20])[0]
            check(code == 1 and [r["ok"] for r in rows] == [True, False]
                  and "batch already wrote" in rows[1]["error"] and width == (32 if order == paths else 16),
                  "batch: a change of case cannot overwrite the first picture")
        else:
            check(code == 0 and [r["ok"] for r in rows] == [True, True]
                  and sorted(os.listdir(out)) == ["Chair_0000.png", "chair_0000.png", "chair_0001.png"],
                  "batch: keep both spellings on a case-sensitive volume")


def test_linked_outputs(d):
    # Two names of one file, as chair.png and Chair.png are on a Windows drive in WSL.
    for name in ("one", "two", "three"):
        with open(os.path.join(d, name + ".pipe"), "w") as f:
            f.write(f"render(size=({dict(one=16, two=24, three=32)[name]},16),spp=1)\nb=box(1)\n")
    for first, second in (("one", "two"), ("two", "one")):
        out = tempfile.mkdtemp(dir=d)
        a, b = (os.path.join(out, n + ".png") for n in ("one", "two"))
        open(a, "w").close()
        os.link(a, b)
        code, lines, _ = bob("eval", "--out-dir", out, "--ext", "png", *(os.path.join(d, n + ".pipe") for n in (first, second, "three")))
        rows = list(map(json.loads, lines.splitlines()))
        with open(a, "rb") as f:
            width = struct.unpack(">I", f.read(20)[16:20])[0]
        check(code == 1 and [r["ok"] for r in rows] == [True, False, True] and "batch already wrote" in rows[1].get("error", "")
              and width == (16 if first == "one" else 24), "batch: a second name of a file cannot overwrite it")


def test_repeated_output(d):
    # Each frame after the first is appended. Asking twice must not lengthen the movie.
    path = os.path.join(d, "turn.pipe")
    with open(path, "w") as f:
        f.write("render(size=(16,16),spp=1,frames=3)\np=box(1) | move(t,0,0)\n")
    movie = os.path.join(d, "turn.y4m")
    code, _, _ = bob("eval", "--out", movie, path)
    with open(movie, "rb") as f:
        expected = f.read()
    check(code == 0 and expected.count(b"FRAME\n") == 3, "batch: three-frame reference")
    for args in [("--out-dir", d, "--ext", "y4m", "--ext", ".y4m"),
                 ("--out", movie, "--render", movie)]:
        os.remove(movie)
        code, line, _ = bob("eval", "--json", *args, path)
        with open(movie, "rb") as f:
            check(code == 0 and f.read() == expected and len(json.loads(line)["written"]) == 1,
                  "batch: repeated " + args[2] + " writes the movie once")


def test_partial_sequence(d):
    # Frame one cannot be written. Frame zero still belongs to this job
    # when its name comes up again after the output index has grown.
    out = tempfile.mkdtemp(dir=d)
    os.mkdir(os.path.join(out, "spin_0001.png"))
    paths = []
    for name in ["spin"] + [f"part_{i}" for i in range(33)] + ["spin_0000", "tail"]:
        path = os.path.join(d, name + ".pipe")
        with open(path, "w") as f:
            width, frames = (32, 2) if name == "spin" else (16, 1)
            f.write(f"render(size=({width},16),spp=1,frames={frames})\np=box(1)\n")
        paths.append(path)
    code, lines, _ = bob("eval", "--out-dir", out, "--ext", "png", *paths)
    rows = list(map(json.loads, lines.splitlines()))
    check(code == 1 and [r["ok"] for r in rows] == [False] + [True] * 33 + [False, True]
          and "spin_0000.png" in rows[-2].get("error", ""), "batch: keep files from a partial sequence")
    with open(os.path.join(out, "spin_0000.png"), "rb") as f:
        check(struct.unpack(">I", f.read(20)[16:20])[0] == 32, "batch: first frame survives a later failure")


def main():
    d = tempfile.mkdtemp(prefix="bob_batch_test_")
    try:
        test_files_that_scripts_share(d)
        test_frame_collision(d)
        test_frame_case(d)
        if os.name != "nt":  # there only another spelling is found
            test_linked_outputs(d)
        test_partial_sequence(d)
        test_repeated_output(d)
        # Every case (passing and failing) and example, in one batch and one by one.
        files = sorted(glob.glob(os.path.join("bench", "cases", "*.pipe"), root_dir=ROOT))
        files += sorted(glob.glob(os.path.join("examples", "*.pipe"), root_dir=ROOT))
        for sub in ("b", "v", "x"):  # --out-dir writes into a folder that exists
            os.mkdir(os.path.join(d, sub))
        code, out, _ = bob("eval", "--scene", "--out-dir", os.path.join(d, "b"), *files)
        lines = out.splitlines()
        check(code == 1 and len(lines) == len(files), "batch: one line per script, exit 1 when any fails (%d lines)" % len(lines))
        check([json.loads(x)["script"] for x in lines] == files, "batch: lines name their scripts, in order")
        same, diffs = 0, []
        for f, line in zip(files, lines):
            stem = os.path.splitext(os.path.basename(f))[0]
            one = os.path.join(d, stem + ".glb")
            c1, o1, e1 = bob("eval", "--json", "--scene", "--out", one, f)
            rep1 = report(o1) if o1.strip() else {"ok": False, "error": e1.strip()[len("error: "):]}
            glb = os.path.join(d, "b", stem + ".glb")
            ok = rep1 == report(line) and (c1 == 0) == json.loads(line)["ok"]
            if os.path.exists(one) or os.path.exists(glb):
                ok = ok and open(one, "rb").read() == open(glb, "rb").read()
            same += ok
            if not ok:
                diffs.append(f)
        check(not diffs, "batch: %d/%d reports and GLBs identical to single runs %s" % (same, len(files), diffs[:3]))

        # --set replaces a top-level assignment; the result equals the edited script.
        p = os.path.join(d, "table.pipe")
        open(p, "w").write(TABLE)
        edited = os.path.join(d, "edited.pipe")
        open(edited, "w").write(TABLE.replace("w = 1.2", "w = 2").replace('"walnut"', '"steel"'))
        a, b = os.path.join(d, "a.glb"), os.path.join(d, "e.glb")
        c1, o1, _ = bob("eval", "--json", "--set", "w=2", "--set", 'top="steel"', "--out", a, p)
        c2, o2, _ = bob("eval", "--json", "--out", b, edited)
        check(c1 == 0 and report(o1) == report(o2) and open(a, "rb").read() == open(b, "rb").read(),
              "--set: same report and GLB as editing the script")
        c1, o1, _ = bob("eval", "--json", "--set", 'w=1;w=2;top="steel"', p)
        check(c1 == 0 and report(o1) == report(o2), "--set: several in one, the later wins")
        c1, o1, _ = bob("eval", "--json", "--set", "depth=1", p)
        check(c1 == 1 and "no top-level" in o1, "--set: an unknown name is an error: " + o1.strip())
        c1, o1, _ = bob("eval", "--json", "--set", "w", p)
        check(c1 == 1 and "name=value" in o1, "--set: a bare name is an error")
        c1, _, e1 = bob("eval", "--set", "w=(", p)
        check(c1 == 1 and "--set w=(" in e1, "--set: a bad value names the option")

        # --variant: one run each, named <stem>_<k>, from a script on standard input too.
        code, out, _ = bob("eval", "--out-dir", os.path.join(d, "v"), "--variant", "w=0.8", "--variant", 'w=2;top="steel"',
                           "--variant", "w=0", p)
        reps = [json.loads(x) for x in out.splitlines()]
        check(code == 1 and [r["ok"] for r in reps] == [True, True, False] and reps[1]["set"] == 'w=2;top="steel"',
              "--variant: one line each, a failing one does not stop the rest")
        check(sorted(os.listdir(os.path.join(d, "v"))) == ["table_0.glb", "table_1.glb"]
              and open(os.path.join(d, "v", "table_1.glb"), "rb").read() == open(b, "rb").read(),
              "--variant: <stem>_<k>.glb, byte-identical to the edited script")
        code, out, _ = bob("eval", "--variant", "w=0.8", "--variant", "w=2", "-", stdin=TABLE)
        reps = [json.loads(x) for x in out.splitlines()]
        check(code == 0 and len(reps) == 2 and report(out.splitlines()[1])["parts"]["table"]["bbox_max"][0] == 1,
              "--variant: a script from standard input serves every variant")
        code, out, _ = bob("eval", "--out-dir", os.path.join(d, "x"), "--ext", "stl", "--ext", "obj", p, edited)
        check(code == 0 and sorted(os.listdir(os.path.join(d, "x"))) == ["edited.obj", "edited.stl", "table.obj", "table.stl"],
              "batch: --ext picks the formats")
        code, _, err = bob("eval", "--out", a, p, edited)
        check(code == 1 and "--out-dir" in err, "batch: --out is refused")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("%s: %d failed" % ("FAIL" if FAILS else "PASS", len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
