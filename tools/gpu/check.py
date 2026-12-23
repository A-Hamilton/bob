#!/usr/bin/env python3
"""Does the graphics card of this machine draw Bob's pictures as the CPU does, and how fast?

    python3 check.py [SCENE..]          the fastest card, under 5 minutes; SCENE is the name of a file in scenes/
    python3 check.py --cards            every card that `bob-gpu devices` lists
    python3 check.py --bench [SCENE..]  speed and noise of Bob on the card, Bob on the CPU and Blender's Cycles
                                        on the same card; BLENDER names its program, CYCLES_DEVICE=OPTIX another way
                                        to use the card, SCENE is cup, interior or still

Needs Linux with the driver of the card, and Python 3.8. Prints a report and writes it to report.txt,
failures first. BOB names another bob-gpu than the one beside this file or in target/.
"""
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
BOB = Path(os.environ.get("BOB") or next((p for p in (HERE / "bob-gpu", ROOT / "target/bob-gpu") if p.is_file()), "bob-gpu")).resolve()
EQUAL = next(p for p in (HERE / "bench", ROOT / "docs/render_compare/equal_time") if p.is_dir())
SIZE, SPP = (480, 270), 64
failures, lines = [], []


def say(text):
    print(text, flush=True)
    lines.append(text)


def run(command, limit=240, **more):
    start = time.time()
    try:
        p = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=limit, **more)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = (e.stdout or b"").decode() + f"\nstopped after {limit} s", 1
    except OSError as e:
        out, code = str(e), 1
    if code:
        raise RuntimeError(" / ".join(out.strip().splitlines()[-4:])[:600] or f"ended with {code}")
    return out, time.time() - start


def pixels(path):
    """The colours of a PNG with 8 bits, three bytes a pixel."""
    data, at, body = path.read_bytes(), 8, b""
    while at < len(data):
        n, kind = int.from_bytes(data[at:at + 4], "big"), data[at + 4:at + 8]
        if kind == b"IHDR":
            w, h, deep = int.from_bytes(data[at + 8:at + 12], "big"), int.from_bytes(data[at + 12:at + 16], "big"), {2: 3, 6: 4}[data[at + 17]]
        body += data[at + 8:at + 8 + n] if kind == b"IDAT" else b""
        at += n + 12
    raw, old, out = zlib.decompress(body), bytearray(w * deep), bytearray()
    for y in range(h):
        first = y * (w * deep + 1)
        how, row = raw[first], bytearray(raw[first + 1:first + 1 + w * deep])
        for i in range(len(row)) if how else ():
            a, b = row[i - deep] if i >= deep else 0, old[i]
            if how == 4:
                c = old[i - deep] if i >= deep else 0
                p = a + b - c
                b = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            row[i] = (row[i] + (a if how == 1 else (a + b) // 2 if how == 3 else b)) & 255
        out += row if deep == 3 else bytes(x for i, x in enumerate(row) if i % 4 < 3)
        old = row
    return w, h, bytes(out)


def waves():
    """The normal map of scenes/flag.pipe, as a Radiance .hdr."""
    line = [math.cos(math.pi * i / 4) * 0.35 for i in range(16)]
    long = [[math.sqrt(1 + x * x + y * y) for x in line] for y in line]
    return b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 16 +X 16\n" + bytes(
        v for j, y in enumerate(line) for i, x in enumerate(line) for v in (*(int((c / long[j][i] + 1) * 128) for c in (-x, -y, 0.99)), 128))


def rmse(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def blocks(picture, side=15):
    """The mean colours of squares, in which the noise is gone and a wrong light is not."""
    w, h, p = picture
    return [sum(sum(p[(y + j) * w * 3 + x * 3 + c:(y + j) * w * 3 + (x + side) * 3 + c:3]) for j in range(side)) / side ** 2
            for y in range(0, h - side + 1, side) for x in range(0, w - side + 1, side) for c in range(3)]


def bob(script, out, how, *options):
    """Renders a picture. What Bob says of it, the time of the render and that of the whole program, in seconds."""
    text, took = run([BOB, "render", *how, *options, "--out", out, script], cwd=script.parent)
    line = next(l for l in text.splitlines() if l.startswith("render "))
    return line, sum(float(x) for x in re.findall(r"=([\d.]+)ms", line)) / 1000, took


def cards():
    out = run([BOB, "devices"], 60)[0]
    say(out.strip())
    return re.findall(r"^(\d+) +(.*?)(  used by --gpu)?$", out, re.M)


def check(card, name, names, tmp):
    how = ["--device", card]
    (tmp / "waves.hdr").write_bytes(waves())
    say(f"-- {name} against this machine's CPU, {SIZE[0]}x{SIZE[1]}, {SPP} samples, no denoiser")
    plain = None
    for script in sorted((HERE / "scenes").glob("*.pipe")):
        if names and script.stem not in names:
            continue
        try:
            cpu, gpu = tmp / f"{script.stem}-cpu.png", tmp / f"{script.stem}-card.png"
            plain = tmp / f"{script.stem}.pipe"
            if not plain.exists():
                plain.write_text(re.sub(r"^(render|photo)\(size=\(\d+, *\d+\), spp=\d+", rf"\1(size=({SIZE[0]},{SIZE[1]}), spp={SPP}, denoise=false", script.read_text(), flags=re.M))
                for f in script.parent.iterdir():
                    if f.suffix in (".png", ".hdr", ".obj") and not (tmp / f.name).exists():
                        (tmp / f.name).symlink_to(f)
                bob(plain, cpu, ["--cpu"])
            line, _, _ = bob(plain, gpu, how)
            a, b = pixels(cpu), pixels(gpu)
            off, wide, ratio = rmse(a[2], b[2]), rmse(blocks(a), blocks(b)), sum(b[2]) / max(sum(a[2]), 1)
            wrong = "backend=gpu" not in line or off > 13 or wide > 1.5 or abs(ratio - 1) > 0.02
            say(f"{'FAIL' if wrong else 'ok  '} {script.stem:6} {20 * math.log10(255 / max(off, 1e-3)):5.1f} dB, brightness x{ratio:.4f}, "
                f"areas differ by {wide:.2f} of 255" + ("" if "backend=gpu" in line else "  NOT RENDERED ON THE CARD"))
            if wrong:
                failures.append(f"{name}: {script.stem}: the picture is not the CPU's")
        except (RuntimeError, StopIteration, OSError) as e:
            failures.append(f"{name}: {script.stem}: {e!r}")
            say(f"FAIL {script.stem}: {e!r}")
    big = [HERE / f"scenes/{s}.pipe" for s in ("still", "room", "fur", "rain") if not names or s in names]
    try:
        same = [tmp / f"same{i}.png" for i in range(2)]
        for p in same:
            bob(plain, p, how)
        say("the same scene twice: " + ("the same picture" if same[0].read_bytes() == same[1].read_bytes() else "NOT the same picture"))
        for s in big:
            line, took, whole = bob(s, same[0], how, "--size", "1920x1080", "--spp", "64")
            say(f"{s.stem:6} 1920x1080, 64 samples: {took:.2f} s, {1920 * 1080 * 64 / took / 1e6:.0f} million paths a second, whole program {whole:.1f} s")
    except (RuntimeError, StopIteration, OSError) as e:
        failures.append(f"{name}: speed: {e!r}")


def bench(card, name, names, tmp):
    """Medians of three runs after one to warm up. Noise is the difference from the program's own picture with 8 times the samples."""
    size, spp = (1280, 720), 128
    blender = os.environ.get("BLENDER", "blender")
    cycles = os.environ.get("CYCLES_DEVICE") or ("HIP" if name.startswith("AMD") else "CUDA")
    try:
        say(run([blender, "--version"], 60)[0].splitlines()[0] + f", Cycles with {cycles}")
    except (RuntimeError, IndexError) as e:
        blender = ""
        say(f"no Blender (set BLENDER to its program): {e}")
    say(f"-- {size[0]}x{size[1]}, {spp} samples, 8 bounces, no denoiser, no adaptive sampling, the same triangles, lights and camera")
    say(f"{'':10}{'':12}{'render':>9}{'whole':>9}   noise (of 255)")
    for scene in names:
        script = tmp / f"{scene}.pipe"
        text = (EQUAL / f"{scene}.pipe").read_text()
        config = json.loads((EQUAL / f"{scene}.json").read_text())
        hdr = config["world"].get("hdri")
        if hdr:
            found = next((p for p in (EQUAL / hdr, EQUAL / Path(hdr).name) if p.is_file()), None)
            if not found:
                say(f"{scene}: left out, {Path(hdr).name} is not here (bench/photoreal/fetch_hdr.sh)")
                continue
            text, config["world"]["hdri"] = text.replace(hdr, str(found.resolve())), str(found.resolve())
        config.update(size=size, glb=str(tmp / f"{scene}.glb"))
        (tmp / f"{scene}.json").write_text(json.dumps(config))

        def ours(how, n, seed=1):
            script.write_text(re.sub(r"spp=\d+(.*)threads=4\)", rf"spp={n}\1denoise=false, seed={seed})", text))
            _, took, whole = bob(script, tmp / "b.png", how, "--size", "%dx%d" % size)
            return took, whole, pixels(tmp / "b.png")[2] if n != spp or seed > 1 else None

        def theirs(how, n, seed=1):
            out, whole = run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", EQUAL / "cycles_scene.py", "--",
                              tmp / f"{scene}.json", tmp / "c.png", "spp", n, "0", seed], env={**os.environ, "CYCLES_DEVICE": how})
            return float(re.search(r"RENDER_SECONDS=([\d.]+)", out)[1]), whole, pixels(tmp / "c.png")[2] if n != spp or seed > 1 else None

        for who, make, how in (("Bob, card", ours, ["--device", card]), ("Cycles", theirs, cycles), ("Bob, CPU", ours, ["--cpu"])):
            try:
                if who == "Bob, CPU":
                    took, whole, _ = make(how, spp // 8)
                    say(f"{scene:10}{who:12}{took * 8:8.2f}s{'':10}   {len(os.sched_getaffinity(0))} cores; from {spp // 8} samples")
                    continue
                if make is theirs and not blender:
                    continue
                if make is theirs:
                    run([BOB, "eval", "--scene", "--out", tmp / f"{scene}.glb", script], cwd=tmp)
                make(how, spp)
                times = [make(how, spp, seed) for seed in (2, 3, 4)]
                far = make(how, spp * 8, 9)[2]
                say(f"{scene:10}{who:12}{statistics.median(t[0] for t in times):8.2f}s{statistics.median(t[1] for t in times):8.2f}s"
                    f"   {statistics.median(rmse(t[2], far) for t in times):.2f}")
            except (RuntimeError, StopIteration, OSError, TypeError) as e:
                failures.append(f"{scene}: {who}: {e!r}")


def main():
    start = time.time()
    words = [a for a in sys.argv[1:] if not a.startswith("-")]
    unknown = {a for a in sys.argv[1:] if a.startswith("-")} - {"--cards", "--bench"}
    if unknown or not set(words) <= ({"cup", "interior", "still"} if "--bench" in sys.argv else {p.stem for p in (HERE / "scenes").glob("*.pipe")}):
        sys.exit(__doc__)
    try:
        say(f"{platform.platform()}, {len(os.sched_getaffinity(0))} cores")
        found = cards()
        if not found:
            failures.append("no usable card, see the lines above")
        with TemporaryDirectory() as tmp:
            for card, name, best in found:
                if not (best or "--cards" in sys.argv):
                    continue
                if "--bench" in sys.argv:
                    bench(card, name, words or ["still", "cup", "interior"], Path(tmp))
                else:
                    check(card, name, words, Path(tmp))
    except (RuntimeError, OSError) as e:
        failures.append(repr(e))
    head = f"{'PASSED' if not failures else str(len(failures)) + ' FAILED'} in {time.time() - start:.0f} s"
    report = "\n".join([head, *(f"FAILURE {f}" for f in failures), *lines]) + "\n"
    Path("report.txt").write_text(report)
    print("\n".join([head, *(f"FAILURE {f}" for f in failures)]))
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
