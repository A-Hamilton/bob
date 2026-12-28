#!/usr/bin/env python3
"""How many tokens an AI agent spends on Bob, this version against another one.

    BOB=path/to/bob OLD_BOB=path/to/other/bob python3 bench/tokens.py [--old-rev v1.3] [--ranks cl100k_base.tiktoken] [--json FILE]

Ten whole jobs, each from a fresh start: read what there is to read, write a script, run it, fix a
mistake (half of them have one), look at a preview, change something, look, make the final files. Each is done from a
shell with the skill (skills/bob) and through the MCP server (tools/mcp/bob-mcp.py). No AI is asked: the scripts, the
mistakes and the changes are fixed and are the same for both programs. Everything else is really run and
counted: the texts of the skill and of `bob spec`, the MCP tools as listed, each report, warning and
error, and the pictures. The older texts are taken from git (--old-rev).

An agent does what the texts of its version tell it, and that is all that differs:
- The older ones send it to a whole topic of `bob spec` for a gear or a thread; the present ones to
  `bob spec gear`. Where a job needs a whole topic, both read it.
- The older MCP server needs the whole script in each call; the present one keeps it and takes edits. In a shell
  both edit the file.
The column "as before" is this version used in the older way, so only its shorter texts count.

Not counted: what a client adds round each call (the same for both, for the calls are as many), the
agent's own thinking, and that a conversation is sent again with each turn (mostly from a cache).

Counting. By default an estimate: the rule of bench/results/BLENDER.md, one token per word and per sign.
With --ranks FILE (or $TOKEN_RANKS) and the Python module tiktoken, the tokenizer cl100k_base from that
file; nothing is downloaded. Neither is the tokenizer of the model you use, whose numbers will be
others; what counts is the ratio. A picture is width x height / 750, as for Claude.
"""
import argparse
import base64
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# name; the whole topics that the older texts send an agent to; the words that the present ones do (a topic where it
# is needed whole); whether the skill sends it to scenes.md; the script; its mistake and the fix; the change.
JOBS = [
    ("mug", [], [], False, '''body = cyl(0.04, 0.09, z0=0, segs=96)
  | add(arc_tube((0.04,0,0.047), 0.026, rz=0.028, start=-90, end=90, r=0.0055))
  | cut(cyl(0.036, 0.09, z0=0.005, segs=96))
  | bevel(top_rim, 0.001, segs=3) | smooth() | mat("ceramic", color=(0.86,0.9,0.93))
table = box(0.8, 0.6, 0.03, z0=-0.03) | bevel(top_rim, 0.004, segs=3) | mat("walnut")
light("area", at=(-0.5,-0.4,0.6), look=(0,0,0.04), power=14, size=0.3)
camera((0.22,-0.3,0.2), (0.01,0,0.04), fov=30)
render(size=(800,600), spp=64)
''', ("rz=0.028, start=-90, end=90, r=0.0055))", "rz=0.028, start=-90, end=90, r=0.0055)"), ("color=(0.86,0.9,0.93)", "color=(0.2,0.35,0.6)")),
    ("bracket to print", [], [], False, '''units("mm")
w = 60
t = 5
hole = 4.5
_plate = box(w, 40, t, z0=0) | bevel(vertical, 4, segs=4)
_wall = box(w, t, 45, z0=0, at=(0,17.5,0))
_rib = extrude2d([(0,0),(25,0),(0,25)], t) | rot(90,0,-90) | move(t/2,15.5,t-0.5)
bracket = _plate | add(_wall) | add(_rib)
  | cut(cyl(hole/2, 3*t, segs=48), at=[(x,-8,0) for x in (-20,20)])
  | cut(cyl(hole/2, 4*t, axis=y, segs=48), at=[(x,17.5,32) for x in (-20,20)])
render(size=(640,480), spp=32)
''', None, ("hole = 4.5", "hole = 5.5")),
    ("pair of gears", ["sculta"], ["gear"], False, '''units("mm")
m = 2
z1 = 24
z2 = 12
big = gear(z1, module=m, h=8, bore=5) | cut(cyl(3, 20, segs=32), at=[(14*cos(radians(60*i)),14*sin(radians(60*i)),0) for i in range(6)]) | mat("brass")
small = gear(z2, module=m, h=8, bore=4) | rot(0,0,180/z2) | move(m*(z1+z2)/2,0,0) | mat("steel")
base = box(110, 70, 4, at=(18,0,-8)) | bevel(vertical, 6, segs=4) | mat("black_plastic")
axle = cyl(4.8, 16, at=(0,0,-1), segs=48) | mat("steel")
camera((70,-90,80), (14,0,0), fov=32)
render(size=(800,600), spp=64)
''', ('big = gear(z1, module=m, h=8, bore=5)', 'big = gear(z1, module=m, thickness=8, bore=5)'), ("z1 = 24", "z1 = 30")),
    ("bolt and nut", ["sculta"], ["thread"], False, '''units("mm")
r = 4
pitch = 1.25
head = polygon(6, 7.5, 5.5, z0=0) | bevel(top_rim, 0.5)
bolt = head | add(cyl(r, 12, z0=5, segs=64)) | add(thread(r*0.85, r, pitch, 14) | align_z0(16)) | mat("steel")
_hole = cyl(r+0.2, 9, segs=64)
nut = polygon(6, 7.5, 6.5, z0=0) | cut(_hole | move(0,0,3)) | bevel(top_rim, 0.4) | move(22,0,0) | mat("steel")
camera((45,-60,45), (10,0,14), fov=30)
render(size=(640,640), spp=48)
''', ('polygon(6, 7.5, 5.5, z0=0) | bevel(top_rim, 0.5)', 'polygon(6, 7.5, 5.5, z0=0) | chamfr(top_rim, 0.5)'), ("pitch, 14)", "pitch, 20)")),
    ("door sign", ["sculta"], ["text3d"], False, '''units("mm")
label = "STUDIO 4"
plate = box(160, 50, 4, z0=0) | bevel(vertical, 8, segs=8) | bevel(top_rim, 0.8, segs=2)
  | cut(cyl(2.2, 20, segs=32), at=[(-72,0,0),(72,0,0)]) | mat("walnut")
letters = text3d(label, size=22, depth=3) | move(0,0,3.5) | mat("brass")
camera((0,-150,190), (0,0,0), fov=40)
render(size=(900,500), spp=64)
''', None, ('label = "STUDIO 4"', 'label = "STUDIO 12"')),
    ("desk lamp", ["materials"], ["materials"], False, '''foot = cyl(0.09, 0.02, z0=0, segs=96) | bevel(top_rim, 0.004, segs=4) | mat("black_paint", metallic=0.6, roughness=0.35)
arm = tube(spline([(0,0,0.015),(0,0.02,0.2),(0,-0.02,0.38),(0,-0.14,0.45)], 10), r=0.007, segs=24) | smooth() | mat("brushed_steel")
shade = revolve([(0.03,0.05),(0.05,0.045),(0.1,-0.04),(0.097,-0.04),(0.047,0.041),(0.03,0.046),(0.03,0.05)], segs=96)
  | smooth(40) | move(0,-0.15,0.41) | mat("paint", color=(0.75,0.2,0.12), roughness=0.4)
bulb = sphere(0.026, at=(0,-0.15,0.4)) | mat("bulb", emissive=(1,0.85,0.6), emission=12)
desk = box(1.4, 0.8, 0.04, z0=-0.04) | mat("wood", color=(0.5,0.33,0.2), plank=0.12, wear=0.3)
light("area", at=(-1,-1,1.2), look=(0,0,0.2), power=12, size=0.6)
camera((0.7,-0.95,0.5), (0,-0.04,0.22), fov=34)
render(size=(800,800), spp=96)
''', None, ("color=(0.75,0.2,0.12)", "color=(0.12,0.35,0.3)")),
    ("turning model", ["anim"], ["anim"], False, '''render(frames=48, fps=24, size=(480,480), spp=24)
_body = box(0.5, 1, 0.2, z0=0.09) | bevel(all, 0.06, segs=3)
_cab = box(0.42, 0.5, 0.2, z0=0.27, at=(0,0.05,0)) | bevel(top_rim, 0.08, segs=3)
_all = [(x,y,0.1) for x in (-0.24,0.24) for y in (-0.32,0.32)]
car = _body | add(_cab) | rot(0,0,180*t) | mat("paint", color=(0.75,0.19,0.13))
wheels = cyl(0.1, 0.08, axis=x, at=_all, segs=32) | rot(0,0,180*t) | mat("rubber")
stand = cyl(0.8, 0.05, z0=-0.05, segs=96) | mat("concrete")
camera((1.6,-1.8,1.3), (0,0,0.15), fov=36)
''', ("_all = [(x,y,0.1) for x in (-0.24,0.24) for y in (-0.32,0.32)]\n", "_all = [(x,y,0.1) for x in (-0.24,0.24) for y in (-0.32,0.32)]\nturn = rot(0,0,360*t/2)\n"), ("fps=24", "fps=12")),
    ("waving figure", ["rig"], ["rig"], True, '''render(frames=24, fps=24, size=(480,640), spp=24)
rig = skeleton("biped", 1.7)
_leg = tube([(0.09,0,0.9),(0.09,0,0.5),(0.09,0.01,0.06)], [0.09,0.065,0.05])
_foot = tube([(0.09,0.03,0.04),(0.09,-0.16,0.03)], [0.04,0.03])
_arm = tube([(0,0,1.35),(0.18,0,1.38),(0.38,0,1.15),(0.53,0,0.95),(0.6,-0.03,0.8)], [0.06,0.06,0.045,0.035,0.03])
_half = join(_leg, _foot, _arm)
_body = join(_half | mirror(x), tube([(0,0,0.85),(0,0,1.1),(0,0,1.35),(0,0,1.5)], [0.14,0.13,0.14,0.05]), sphere(0.11, at=(0,0,1.6))) | remesh(0.03)
p = cycle(rig, "wave", t)
body = _body | bind(p) | smooth(60) | mat("skin", color=(0.79,0.56,0.42))
camera((1.2,-3.4,1.5), (0,0,0.9), fov=34)
''', None, ('"wave"', '"walk"')),
    ("row of trees", ["sculta"], ["inst", "join", "scatter"], True, '''_trunk = tube([(0,0,0),(0.03,0,0.8),(0,0.04,1.6)], [0.12,0.05], segs=8) | mat("bark", color=(0.3,0.2,0.13))
_top = join(icosphere(0.6, 2, at=(0,0,2)), icosphere(0.45, 2, at=(0.35,0.1,1.6)), icosphere(0.4, 2, at=(-0.32,-0.12,1.65)))
  | flat() | mat("leaf", color=(0.25,0.45,0.18))
spots = [(2.2*i + 0.3*rand(i), 0.5*rand(i, seed=1), 0) for i in range(-3, 4)]
inst(_trunk, at=spots, name="trunk")
inst(_top, at=spots, name="crown")
path = box(18, 1.2, 0.06, z0=0, at=(0,-2,0)) | mat("concrete")
lawn = box(40, 40, 0.1, z0=-0.1) | mat(color="#89b36c", roughness=1)
world(physical=2, sun=(-0.5,-1,0.6))
camera((5,-9,3), (0,0,1), fov=42)
render(size=(960,540), spp=64)
''', ("sun=(-0.5,-1,0.6))", "sun=(-0.5,-1,0.6)"), ("range(-3, 4)", "range(-4, 5)")),
    ("table in sizes", [], [], False, '''w = 1.2
top = "walnut"
_leg = cyl(0.03, 0.72, z0=0)
table = box(w, 0.8, 0.04, z0=0.7) | bevel(vertical, 0.05, segs=6)
  | add(_leg, at=[(x,y,0) for x in (0.1-w/2,w/2-0.1) for y in (-0.3,0.3)]) | mat(top)
light("area", at=(-2,-3,4), look=(0,0,0), power=600, size=1)
camera((2,-2.5,1.8), (0,0,0.4), fov=35)
render(size=(640,480), spp=48)
''', None, ("0.8, 0.04, z0=0.7", "0.8, 0.05, z0=0.69")),
]
# The last job ends in a batch: three sizes in one call.
SIZES = [{"w": 0.8}, {"w": 1.6, "top": "oak_wood"}, {"w": 2}]
RUNS = {}
CHEAP = ["--spp", "1"]  # added to renders, and not counted: what comes back is the same, the time is not


def rule(s):
    return len(re.findall(r"\w+|[^\w\s]", s))


def tokenizer(path):
    import tiktoken

    ranks = {}
    with open(path, "rb") as f:
        for line in f:
            word, rank = line.split()
            ranks[base64.b64decode(word)] = int(rank)
    if len(ranks) != 100256:
        sys.exit("%s is not cl100k_base.tiktoken" % path)
    split = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    e = tiktoken.Encoding("cl100k_base", pat_str=split, mergeable_ranks=ranks, special_tokens={})
    return lambda s: len(e.encode(s, disallowed_special=()))


class Count:
    """The tokens of a job: read before it starts, come back from runs, written."""

    def __init__(self, count):
        self.count, self.read, self.back, self.wrote = count, 0, 0, 0

    def picture(self, png):
        if len(png) < 24:
            raise ValueError("PNG too short to read dimensions")
        w, h = struct.unpack(">II", png[16:24])
        self.back += round(w * h / 750)


class Side:
    """One version: its program, its texts, and whether its agent works in the present way."""

    def __init__(self, bob, tree, present, count):
        self.bob, self.tree, self.present, self.count = os.path.abspath(bob), tree, present, count

    def text(self, path):
        with open(os.path.join(self.tree, path), encoding="utf-8") as f:
            return f.read()

    def words(self, job):
        return job[2] if self.present else job[1]


def shell(side, job, d):
    """The job from a shell, with files that the agent writes and edits."""
    name, _, _, scenes, script, slip, change = job
    c = Count(side.count)

    def run(command, more=(), reading=False):
        """What the agent types; `more` is added to it uncounted. The same is not run twice."""
        c.wrote += c.count(command)
        argv = [side.bob] + [a.strip("'") for a in re.findall(r"'[^']*'|\S+", command)][1:] + list(more)
        key = (*argv, "" if reading else text)
        if key not in RUNS:
            r = subprocess.run(argv, cwd=d, capture_output=True, text=True, timeout=120)
            png = os.path.join(d, "s.png")
            RUNS[key] = r, open(png, "rb").read(24) if "s.png" in argv else None
        r, png = RUNS[key]
        if png is not None:
            c.picture(png)
        n = c.count(r.stderr + r.stdout)
        if reading:
            assert r.returncode == 0, r.stderr
            c.read += n
        else:
            c.back += n
        return r

    def save(text):
        with open(os.path.join(d, "s.pipe"), "w") as f:
            f.write(text)

    def edit(text, old, new):
        assert text.count(old) == 1, (name, old)
        c.wrote += c.count("s.pipe") + c.count(old) + c.count(new)
        save(text.replace(old, new))
        return text.replace(old, new)

    c.read += c.count(side.text("skills/bob/SKILL.md"))
    if scenes:
        c.read += c.count(side.text("skills/bob/scenes.md"))
    text = ""
    run("bob spec", reading=True)
    for w in side.words(job):
        run("bob spec " + w, reading=True)
    text = script.replace(*slip) if slip else script
    c.wrote += c.count("s.pipe") + c.count(text)
    save(text)
    if slip:
        r = run("bob eval s.pipe")
        assert r.returncode == 1, (name, r.stdout)
        text = edit(text, slip[1], slip[0])
    r = run("bob eval s.pipe")
    assert r.returncode == 0, (name, r.stderr)
    frames = "--frames 1 " if "frames=" in script else ""
    run("bob eval -q --preview %s--render s.png s.pipe" % frames, CHEAP)
    text = edit(text, *change)
    if name == JOBS[-1][0]:
        sets = " ".join("--variant '%s'" % ";".join("%s=%s" % (k, json.dumps(v)) for k, v in s.items()) for s in SIZES)
        os.makedirs(os.path.join(d, "out"), exist_ok=True)
        r = run("bob eval --out-dir out %s s.pipe" % sets)
        assert r.returncode == 0, r.stdout
        return c
    run("bob eval s.pipe")
    run("bob eval -q --preview %s--render s.png s.pipe" % frames, CHEAP)
    if frames:
        r = run("bob eval -q --render s.y4m --out s.glb s.pipe", CHEAP + ["--frames", "1", "--size", "64x64"])
    else:
        r = run("bob eval -q --render f.png --out s.glb s.pipe", CHEAP + ["--size", "64x64"])
    assert r.returncode == 0, (name, r.stderr)
    return c


class Server:
    def __init__(self, side, d):
        env = dict(os.environ, BOB=side.bob, BOB_MCP_DIR=d)
        self.p = subprocess.Popen([sys.executable, os.path.join(side.tree, "tools/mcp/bob-mcp.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, cwd=d)
        self.n = 0

    def ask(self, method, params):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}).encode() + b"\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())["result"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(20)


def mcp(side, job, d):
    """The job through the MCP server: the agent has no files of its own."""
    name, _, _, _, script, slip, change = job
    c = Count(side.count)
    server = Server(side, d)

    def call(tool, args, more=None, reading=False):
        # A text counts as it is, any other value as JSON.
        c.wrote += c.count(tool) + sum(c.count(k) + c.count(v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))) for k, v in args.items())
        key = (side.bob, side.tree, text, json.dumps([args.get(k) for k in ("out", "preview")])) if tool == "render" else None
        r = RUNS.get(key) or server.ask("tools/call", {"name": tool, "arguments": dict(args, **(more or {}))})
        if key:  # the same picture is not made twice
            RUNS[key] = r
        for x in r["content"]:
            if x["type"] == "image":
                c.picture(base64.b64decode(x["data"]))
            elif reading:
                c.read += c.count(x["text"])
            else:
                c.back += c.count(x["text"].replace(tmp, "/home/me"))
        return r

    tmp, text = os.path.dirname(d), ""
    c.read += c.count(server.ask("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}})["instructions"])
    for t in server.ask("tools/list", {})["tools"]:
        c.read += c.count(json.dumps({k: t[k] for k in ("name", "description", "inputSchema")}, separators=(",", ":")))
    call("spec", {}, reading=True)
    if side.present and side.words(job):
        call("spec", {"topic": " ".join(side.words(job))}, reading=True)
    else:
        for w in side.words(job):
            call("spec", {"topic": w}, reading=True)
    text = script.replace(*slip) if slip else script
    sent = {"path": "s.pipe", "script": text} if side.present else {"script": text}
    if slip:
        r = call("eval", sent)
        assert r["isError"], name
        text = text.replace(slip[1], slip[0])
        sent = {"path": "s.pipe", "edits": [[slip[1], slip[0]]]} if side.present else {"script": text}
    r = call("eval", sent)
    assert not r["isError"], (name, r)
    still = {"frames": 1} if "frames=" in script else {}
    sent = {"path": "s.pipe"} if side.present else {"script": text}
    r = call("render", {**sent, "out": "s.png", "preview": True, **still}, {"spp": 1})
    assert not r["isError"], (name, r)
    text = text.replace(*change)
    sent = {"path": "s.pipe", "edits": [list(change)]} if side.present else {"script": text}
    if name == JOBS[-1][0]:
        r = call("eval", {**sent, "sets": SIZES, "out_dir": "out"})
    else:
        call("eval", {**sent, "out": ["s.glb"]}, {"out": ["s.glb"]})
        sent = {"path": "s.pipe"} if side.present else {"script": text}
        if still:
            r = call("render", {**sent, "out": "s.y4m"}, {"spp": 1, "frames": 1, "size": "64x64"})
        else:
            r = call("render", {**sent, "out": "s.png"}, {"spp": 1})
    assert not r["isError"], (name, r)
    server.close()
    return c


def many(side, d):
    """Tokens a model, as the README says them: 20 sizes and colours of the table in one MCP call, in 20 calls with the
    whole script each, and in 20 calls with edits."""
    script, server, spent = JOBS[-1][4], Server(side, d), []
    sets = [{"w": round(0.8 + 0.05 * i, 2), "top": ["walnut", "oak_wood", "steel", "marble"][i % 4]} for i in range(20)]
    changed = [script.replace("w = 1.2", "w = %s" % s["w"]).replace('"walnut"', '"%s"' % s["top"]) for s in sets]
    calls = [[{"script": script, "sets": sets, "out_dir": "all"}], [{"script": t, "out": ["t%d.glb" % i]} for i, t in enumerate(changed)]]
    last = {"w": 1.2, "top": "walnut"}
    calls.append([])
    for i, new in enumerate(sets):
        edits = [["w = %s\n" % last["w"], "w = %s\n" % new["w"]], ['"%s"' % last["top"], '"%s"' % new["top"]]]
        calls[2].append({"path": "t.pipe", "edits": edits, "out": ["t%d.glb" % i], **({} if i else {"script": script})})
        last = new
    for way in calls:
        n = 0
        for args in way:
            r = server.ask("tools/call", {"name": "eval", "arguments": args})
            assert not r["isError"], r
            n += side.count("eval") + sum(side.count(k) + side.count(v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))) for k, v in args.items())
            n += side.count(r["content"][0]["text"].replace(os.path.dirname(d), "/home/me"))
        spent.append(n / 20)
    server.close()
    return spent


def texts_of(rev, d):
    for path in ("skills/bob/SKILL.md", "skills/bob/scenes.md", "tools/mcp/bob-mcp.py"):
        data = subprocess.run(["git", "-C", ROOT, "show", "%s:%s" % (rev, path)], capture_output=True, check=True).stdout
        os.makedirs(os.path.join(d, os.path.dirname(path)), exist_ok=True)
        with open(os.path.join(d, path), "wb") as f:
            f.write(data)
    return d


def less(a, b):
    return "%.0f%%" % (100 * (1 - b / a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-rev", default="v1.3")
    ap.add_argument("--ranks", default=os.environ.get("TOKEN_RANKS"))
    ap.add_argument("--json")
    a = ap.parse_args()
    new, old = os.environ.get("BOB", os.path.join(ROOT, "bazel-bin/bob")), os.environ.get("OLD_BOB")
    if not old:
        sys.exit("OLD_BOB=path/to/an/older/bob is what this one is compared with")
    count = tokenizer(a.ranks) if a.ranks else rule
    how = "tokenizer cl100k_base" if a.ranks else "ESTIMATE: one token per word and per sign, as in bench/results/BLENDER.md"
    print("Counted by: %s. Pictures: width x height / 750.\n" % how)
    result = {"counted_by": how, "jobs": []}
    with tempfile.TemporaryDirectory() as tmp:
        before = texts_of(a.old_rev, os.path.join(tmp, "old"))
        sides = [("old", Side(old, before, False, count)), ("as_before", Side(new, ROOT, False, count)), ("new", Side(new, ROOT, True, count))]
        total = {}
        for way, do in (("shell", shell), ("mcp", mcp)):
            print("%-18s %28s %10s %28s" % (way, "older: read+back+wrote=all", "as before", "this: read+back+wrote=all"))
            for job in JOBS:
                row = {}
                for key, side in sides:
                    os.mkdir(d := os.path.join(tmp, "work%d" % len(os.listdir(tmp))))
                    c = do(side, job, d)
                    row[key] = [c.read, c.back, c.wrote]
                    for i, n in enumerate(row[key]):
                        total.setdefault((way, key), [0, 0, 0])[i] += n
                show(job[0], row)
                result["jobs"].append(dict(job=job[0], way=way, **row))
            show("all ten", {k: total[way, k] for k, _ in sides})
            print()
        os.mkdir(d := os.path.join(tmp, "many"))
        result["many"] = many(sides[2][1], d)
        result["spec"] = count(subprocess.run([new, "spec"], capture_output=True, text=True).stdout)
    both = {k: [x + y for x, y in zip(total["shell", k], total["mcp", k])] for k, _ in sides}
    show("all, both ways", both)
    work = {k: sum(v[1:]) for k, v in both.items()}
    print("without the reading: %d -> %d, %s fewer" % (work["old"], work["new"], less(work["old"], work["new"])))
    result["all"] = both
    print("bob spec: %d tokens" % result["spec"])
    print("20 variants of a table through MCP, tokens a model: %.0f in one call, %.0f in 20 calls with the script, %.0f in 20 with edits" % tuple(result["many"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)


def show(name, row):
    def one(v):
        return "%d+%d+%d=%d" % (*v, sum(v))

    old, new = sum(row["old"]), sum(row["new"])
    print("%-18s %28s %10d %28s  %s fewer" % (name, one(row["old"]), sum(row["as_before"]), one(row["new"]), less(old, new)))


if __name__ == "__main__":
    main()
