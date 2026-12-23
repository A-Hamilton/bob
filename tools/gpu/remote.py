#!/usr/bin/env python3
"""Check the GPU kernels on any Linux machine with an NVIDIA driver, without Bob.

    python3 remote.py build     compile everything; needs clang 16+ and rustc, no card
    python3 remote.py check     run it on the card (builds first if that was not done)
    python3 remote.py check small      the same at a size for a slow CPU, to try the script itself

`check` renders the packed scenes twice on the CPU's stand-in and on the card, compares the pictures,
and writes report.txt here: failures first, every step tried whatever failed before it.
"""
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPU = HERE / "tools/gpu"
WORK = HERE / "work"
SCENES = sorted(str(p) for p in (HERE / "scenes").glob("*.scene"))
failures, lines = [], []


def run(name, command, limit, env=None):
    start = time.time()
    try:
        p = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=limit, cwd=WORK, env={**os.environ, **(env or {})})
        out, code = (p.stdout + p.stderr).strip(), p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = f"{(e.stdout or b'').decode()[-1500:]}\nstopped after {limit} s", 1
    except OSError as e:
        out, code = str(e), 1
    if code:
        failures.append(f"{name}:\n" + "\n".join([l for l in out.splitlines() if "FAIL" in l or "error" in l.lower() or "stopped" in l] or out.splitlines()[-5:])[:1500])
    return out, code, time.time() - start


def build():
    WORK.mkdir(exist_ok=True)
    clang = next((c for c in ("clang++-18", "clang++-19", "clang++-20", "clang++-17", "clang++-16", "clang++") if shutil.which(c)), "clang++")
    version = run("clang", [clang, "--version"], 20)[0].splitlines()[:1]
    rust = run("rustc", ["rustc", "--version"], 20)[0].splitlines()[:1]
    sys.path.insert(0, str(GPU))
    import build as made
    made.clang = lambda: [clang]
    for f in ("bridge.rs", "replay.rs"):
        shutil.copy(GPU / f, WORK)
    (WORK / "kernels.amd").write_bytes(b"")
    start = time.time()
    for name, step in (("PTX", lambda: made.ptx(WORK / "kernels.ptx")), ("stand-in", lambda: made.standin(WORK / "libstandin.so"))):
        try:
            step()
        except (OSError, subprocess.CalledProcessError) as e:
            failures.append(f"build of the {name}: {e}")
    run("build of replay", ["rustc", "--edition=2021", "-O", "-A", "warnings", "replay.rs", "-o", "replay"], 300)
    lines.append(f"built with {' '.join(version)}, {' '.join(rust)} in {time.time() - start:.0f} s")


def png(path, size):
    raw = path.read_bytes()
    w, h = size
    rows = b"".join(b"\0" + raw[y * w * 4:(y + 1) * w * 4] for y in range(h))
    chunk = lambda kind, data: len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
    path.with_suffix(".png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", w.to_bytes(4, "big") + h.to_bytes(4, "big") + b"\x08\x06\0\0\0")
                                         + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def check(size, spp):
    cpu = {"BOB_GPU_LIB": str(WORK / "libstandin.so")}
    card = {"BOB_GPU_TIMES": "1"}
    passes, pixels = [], f"{size[0]}x{size[1]}"
    out, _, _ = run("stand-in", ["./replay", "--size", "160x90", "--spp", "8", *SCENES], 100, cpu)
    for scene, want in EXPECTED.items():
        got = next((l.partition(", mean ")[2].split()[:3] for l in out.splitlines() if l.startswith(scene + ":")), [])
        if not got or max(abs(float(a) - b) for a, b in zip(got, want)) > 0.15:
            failures.append(f"{scene}: the CPU's picture is not the one made with Bob: mean {got}, not {want}")
    for name, options in (("scenes", ["--size", pixels, "--spp", str(spp)]),
                          ("a million triangles", ["--size", pixels, "--spp", str(max(spp // 4, 1)), "--copies", "52"])):
        files = SCENES if name == "scenes" else [s for s in SCENES if "still" in s]
        key = name.split()[-1]
        for side in ("cpu", "card"):
            (WORK / key / side).mkdir(parents=True, exist_ok=True)
        out, _, took = run(f"{name}, stand-in", ["./replay", "--out", f"{key}/cpu", *options, *files], 400, cpu)
        lines.append(f"-- {name} on this machine's CPU, {took:.0f} s")
        out, _, took = run(f"{name}, card", ["./replay", "--out", f"{key}/card", "--against", f"{key}/cpu", *options, *files], 240, card)
        passes.append(took)
        lines.extend([f"-- {name} on the card, {took:.1f} s"] + out.splitlines())
        for p in (WORK / key).glob("*/*.rgba"):
            png(p, size)
    still = [s for s in SCENES if "still" in s or "sky" in s or "water" in s]
    out, _, took = run("speed", ["./replay", "--size", f"{size[0] * 3}x{size[1] * 3}", "--spp", str(spp * 4), *still], 240, card)
    passes.append(took)
    lines.extend([f"-- {size[0] * 3}x{size[1] * 3}, {spp * 4} samples, on the card, {took:.1f} s"] + out.splitlines()[1:])
    lines.append(f"card in use for {sum(passes):.0f} s")


# Mean red, green and blue of each scene, 160x90 at 8 samples, as the stand-in renders it where Bob is
# and where it was compared with Bob's own CPU renderer pixel by pixel.
EXPECTED = {}


if __name__ == "__main__":
    start = time.time()
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    smi = run("nvidia-smi", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv,noheader"], 30)[0] if what == "check" and WORK.mkdir(exist_ok=True) is None else ""
    if what == "build" or not (WORK / "replay").is_file():
        build()
    if what == "check":
        check(*(((64, 36), 4) if "small" in sys.argv else ((640, 360), 64)))
    head = f"{'PASSED' if not failures else str(len(failures)) + ' FAILED'}  {smi}  {time.time() - start:.0f} s in all"
    report = "\n".join([head, *(f"FAILURE {f}" for f in failures), *lines]) + "\n"
    (HERE / "report.txt").write_text(report)
    print(report)
    sys.exit(bool(failures))
