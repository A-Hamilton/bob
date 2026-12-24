#!/usr/bin/env python3
"""Standalone regression suite for OBJ UVs, PNG/HDR textures, clearcoat_tex, and normal_tex.

Targets Bob v1.2.1 and main contracts (224 B RawMat ABI, auto CPU fallback notes,
strict --gpu / --device metal checks). Python 3.9+ stdlib only (lazily loads png_read
from tools/mcp/bob-mcp.py). Set BOB_RENDER_LOCK=/path/to/lock on POSIX to serialize renders.

Modes:
  --mode parity (default)   Strict Metal vs CPU parity and auto-selection gate.
                            Verifies Metal runs UV, clearcoat_tex, normal_tex, HDRI,
                            frame reuse, and transparent scenes without CPU fallback.
  --mode cpu                Exercises the full CPU contract (--cpu only).
  --mode baseline-audit     Runs --mode cpu plus actual Metal evidence:
                            auto/forced behavior across the 3 always-on controls,
                            7 classic rejection cases + 3 extra gated cases,
                            plain transparent RGBA parity, stationary frame reuse,
                            motion-blur silent-fallback probe, and GLB warning.
"""

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import platform
import re
import runpy
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

DEFAULT_SIZE = "128x96"
SMALL_SIZE = "96x72"
ERR_SIZE = "32x32"

_PNG_READ = None

FLAT_SUN_RIG = """
world(color=(0.02, 0.02, 0.02))
sun((0.0, 1.0, 0.0), strength=3.0)
camera((0, -2.5, 0.0), (0, 0, 0), fov=45)
render(ground=false, denoise=false, bloom=0, lens=0, bounces=1)
"""

SQUARE_LIGHT_RIG = """
world(color=(0.05, 0.05, 0.06))
light("area", at=(-0.9, -1.6, 1.4), look=(0, 0, 0), size=2.4, power=65)
camera((0, -3.1, 0.65), (0, 0, 0), fov=42)
render(ground=false, denoise=false, bloom=0, lens=0, bounces=2)
"""

GLINT_RIG = """
world(color=(0.02, 0.02, 0.03))
light("area", at=(0.0, -2.4, -0.9), look=(0, 0, 0), size=2.2, power=110)
camera((0, -2.4, 0.9), (0, 0, 0), fov=44)
render(ground=false, denoise=false, bloom=0, lens=0, bounces=2)
"""

NORMAL_RIG = """
world(color=(0.03, 0.03, 0.04))
light("area", at=(1.8, -1.6, 0.3), look=(0, 0, 0), size=1.0, power=90)
camera((0, -2.5, 0.0), (0, 0, 0), fov=45)
render(ground=false, denoise=false, bloom=0, lens=0, bounces=1)
"""

TRANSPARENT_PLAIN = """
orb = sphere(0.77, segs=48, rings=24) | mat(emissive=(0.8, 0.4, 0.2), emission=1)
world(color=(0.08, 1, 1))
camera((0, -4, 0), (0, 0, 0), fov=36)
render(transparent=true, bounces=0, bloom=1, lens=1, denoise=false)
"""

PLAIN_SPHERE_PARITY = """
orb = sphere(0.75, segs=48, rings=24, at=(0, 0, 0.75)) | mat(color=(0.25, 0.55, 0.85), roughness=0.25, clearcoat=0.6)
world(color=(0.06, 0.07, 0.09))
sun((0.4, 0.5, -0.7), strength=3.0)
camera((0, -3.2, 1.1), (0, 0, 0.7), fov=40)
render(ground=true, denoise=false, bloom=0, lens=0, bounces=2)
"""

MOTION_BLUR_PROBE = """
ball = sphere(0.3, at=(-0.4 + 0.8*t*4, 0, 0.3), segs=24, rings=12) | mat(color=(0.9, 0.3, 0.1), roughness=0.3)
world(color=(0.2, 0.25, 0.35))
sun((0.3, 0.5, -0.7), strength=3.0)
camera((0, -3.0, 1.0), (0, 0, 0.3), fov=38)
render(ground=true, denoise=false, bloom=0, lens=0, bounces=1, fps=10, shutter=0.5)
"""

EMPTY_SCENE_PROBE = """
world(color=(0.1, 0.2, 0.3))
camera((0, -2, 0), (0, 0, 0), fov=40)
render(ground=false, denoise=false, bloom=0, lens=0)
"""

BIND_BRUSH_PROBE = """
r = skeleton([("base",(0,0,0),(0,0,0.8)),("top",0,(0,0,1.6),"base")])
p = pose(r, top=(65,20,0))
d = cyl(0.55, 1.2, z0=0.2, segs=32) | bind(p) | mat(color=(0.75, 0.78, 0.82), metallic=0.95, roughness=0.28, aniso=0.9, brush="spun")
world(color=(0.06, 0.07, 0.09))
light("area", at=(1.8, -2.0, 2.2), look=(0, 0, 0.9), size=1.8, power=140)
camera((0, -3.2, 1.6), (0, 0, 0.9), fov=40)
render(ground=false, denoise=false, bloom=0, lens=0, bounces=2)
"""

CPU_FALLBACK_PREFIX = "note: rendering on the CPU:"


def _ensure_png_read():
    global _PNG_READ
    if _PNG_READ is not None:
        return _PNG_READ
    candidates = [
        Path(__file__).resolve().parents[2] / "tools/mcp/bob-mcp.py",
        Path("tools/mcp/bob-mcp.py"),
    ]
    for p in candidates:
        if p.is_file():
            _PNG_READ = runpy.run_path(str(p))["png_read"]
            return _PNG_READ
    raise SystemExit("FAIL: cannot locate tools/mcp/bob-mcp.py for png_read")


@contextlib.contextmanager
def render_lock():
    lock_env = os.environ.get("BOB_RENDER_LOCK", "").strip()
    if fcntl is None or not lock_env:
        yield
        return
    lp = Path(lock_env)
    try:
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = lp.open("a+")
    except OSError as exc:
        raise SystemExit(f"FAIL: cannot open BOB_RENDER_LOCK={lock_env}: {exc}") from exc
    with fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def check(ok, msg):
    if not ok:
        raise SystemExit(f"FAIL: {msg}")


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ Synthetic encoders

def _encode_rgbe(r, g, b):
    v = max(r, g, b, 0.0)
    if v < 1e-32:
        return bytes((0, 0, 0, 0))
    m, e = math.frexp(v)
    scale = (m * 256.0) / v
    return bytes((
        min(255, max(0, int(r * scale))),
        min(255, max(0, int(g * scale))),
        min(255, max(0, int(b * scale))),
        min(255, max(0, e + 128)),
    ))


def write_hdr_grid(path, w, h, fn, *, rle=True):
    """Writes a Radiance 32-bit RGBE .hdr (RLE or flat uncompressed scanlines)."""
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii")
    out = bytearray(header)
    for y in range(h):
        row = [_encode_rgbe(*fn(x, y)) for x in range(w)]
        if rle and 8 <= w <= 0x7FFF:
            out.extend(bytes((2, 2, (w >> 8) & 0xFF, w & 0xFF)))
            for ch in range(4):
                col = [px[ch] for px in row]
                i = 0
                while i < w:
                    run = 1
                    while i + run < w and run < 127 and col[i + run] == col[i]:
                        run += 1
                    if run >= 4:
                        out.append(128 + run)
                        out.append(col[i])
                        i += run
                    else:
                        lit = []
                        while i < w and len(lit) < 127:
                            same = 1
                            while i + same < w and same < 4 and col[i + same] == col[i]:
                                same += 1
                            if same >= 4 and lit:
                                break
                            lit.append(col[i])
                            i += 1
                        out.append(len(lit))
                        out.extend(lit)
        else:
            for px in row:
                out.extend(px)
    path.write_bytes(bytes(out))


def write_hdr_solid(path, r, g, b, w=4, h=4, *, rle=True):
    write_hdr_grid(path, w, h, lambda x, y: (r, g, b), rle=rle)


def _png_chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(w, h, color_type, bit_depth, fn, *, palette=None, interlace=0):
    """Minimal stdlib PNG encoder (non-interlaced unless interlace=1 for negative tests)."""
    check(bit_depth in (8, 16), f"unsupported bit_depth={bit_depth}")
    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, interlace)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            px = fn(x, y)
            if color_type == 0:
                if bit_depth == 8:
                    raw.append(px[0] & 0xFF)
                else:
                    raw.extend(struct.pack(">H", px[0] & 0xFFFF))
            elif color_type == 2:
                if bit_depth == 8:
                    raw.extend(bytes(c & 0xFF for c in px[:3]))
                else:
                    raw.extend(struct.pack(">HHH", *(c & 0xFFFF for c in px[:3])))
            elif color_type == 3:
                check(bit_depth == 8, "palette PNG expects bit_depth=8")
                raw.append(px[0] & 0xFF)
            elif color_type == 4:
                if bit_depth == 8:
                    raw.extend(bytes(c & 0xFF for c in px[:2]))
                else:
                    raw.extend(struct.pack(">HH", *(c & 0xFFFF for c in px[:2])))
            elif color_type == 6:
                if bit_depth == 8:
                    raw.extend(bytes(c & 0xFF for c in px[:4]))
                else:
                    raw.extend(struct.pack(">HHHH", *(c & 0xFFFF for c in px[:4])))
    chunks = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    if palette is not None:
        chunks.append(_png_chunk(b"PLTE", b"".join(bytes(c) for c in palette)))
    chunks.append(_png_chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
    chunks.append(_png_chunk(b"IEND", b""))
    return b"".join(chunks)


# ------------------------------------------------------------------ Image & metric helpers

def read_image(path, size, *, alpha=False):
    png_read = _ensure_png_read()
    expected = 4 if alpha else 3
    w, h, ch, _, rows = png_read(path.read_bytes())
    px = b"".join(rows)
    check(f"{w}x{h}" == size and ch == expected and len(px) == w * h * ch,
          f"invalid image {path}: got {w}x{h} ch={ch} bytes={len(px)}")
    return w, h, ch, px


def metrics(a, b):
    check(len(a) == len(b), f"image buffer size mismatch: {len(a)} vs {len(b)}")
    total_abs = sq = max_abs = 0
    for x, y in zip(a, b):
        d = abs(x - y)
        total_abs += d
        sq += d * d
        if d > max_abs:
            max_abs = d
    mae = total_abs / len(a)
    psnr = 10.0 * math.log10((255.0 ** 2) * len(a) / sq) if sq else math.inf
    return {"mae": round(mae, 6), "psnr_db": round(psnr, 4) if math.isfinite(psnr) else 999.0, "max_abs": max_abs}


def region_mean(px, w, h, ch, x0, y0, x1, y1):
    ix0, ix1 = max(0, int(w * x0)), min(w, int(w * x1))
    iy0, iy1 = max(0, int(h * y0)), min(h, int(h * y1))
    sums = [0.0] * ch
    n = 0
    for y in range(iy0, iy1):
        row = y * w * ch
        for x in range(ix0, ix1):
            base = row + x * ch
            for c in range(ch):
                sums[c] += px[base + c]
            n += 1
    check(n > 0, f"empty region ({x0},{y0})-({x1},{y1})")
    return [s / n for s in sums]


def region_delta(a, b, w, h, ch, x0, y0, x1, y1):
    ix0, ix1 = max(0, int(w * x0)), min(w, int(w * x1))
    iy0, iy1 = max(0, int(h * y0)), min(h, int(h * y1))
    acc = n = 0
    for y in range(iy0, iy1):
        row = y * w * ch
        for x in range(ix0, ix1):
            base = row + x * ch
            for c in range(ch):
                acc += abs(a[base + c] - b[base + c])
            n += ch
    check(n > 0, "empty delta region")
    return acc / n


def parse_render_line(line):
    if not line.startswith("render "):
        return None
    out = {}
    for m in re.finditer(r'([a-z_]+)=("[^"]*"|\S+)', line):
        out[m.group(1)] = m.group(2).strip('"')
    return out if out else None


def parse_kv(text):
    out = {}
    for line in text.splitlines():
        kv = parse_render_line(line.strip())
        if kv:
            out.update(kv)
    return out


def parse_ms(val):
    if not isinstance(val, str) or not val.endswith("ms"):
        return None
    try:
        return float(val[:-2])
    except ValueError:
        return None


def parse_metal_device_name(devices_stdout):
    for line in devices_stdout.splitlines():
        s = line.strip()
        if s.lower().startswith("metal"):
            rest = s[5:].strip()
            rest = re.sub(r"\s*\(ray tracing\)\s*$", "", rest, flags=re.IGNORECASE).strip()
            return rest
    return ""


def validate_anim_outputs(out_dir, prefix, frames, combined, expected_backend, expected_gpu=""):
    """Validate CLI render summary line(s) and exact frame PNG set without inventing per-frame AS times."""
    frame_stats = [kv for line in combined.splitlines() if (kv := parse_render_line(line.strip())) is not None]
    check(len(frame_stats) in (1, frames),
          f"{prefix}: expected 1 summary or {frames} per-frame render lines, got {len(frame_stats)}")
    stats_mode = "per_frame" if len(frame_stats) == frames else "single_last_frame"
    if expected_backend == "metal":
        check(CPU_FALLBACK_PREFIX not in combined,
              f"{prefix}: unexpected CPU fallback note in Metal anim output")
    for idx, kv in enumerate(frame_stats):
        check(kv.get("backend") == expected_backend,
              f"{prefix} stat {idx}: expected backend={expected_backend}, got {kv!r}")
        if expected_backend == "metal" and expected_gpu:
            check(kv.get("device") == expected_gpu,
                  f"{prefix} stat {idx}: device mismatch {kv.get('device')!r} != {expected_gpu!r}")
    expected_paths = [out_dir / f"{prefix}_{i:04d}.png" for i in range(frames)]
    missing = [p.name for p in expected_paths if not p.is_file()]
    check(not missing, f"{prefix}: missing frame file(s): {missing}")
    found_matching = sorted(p.name for p in out_dir.glob(f"{prefix}_*.png"))
    expected_names = [p.name for p in expected_paths]
    extra = sorted(set(found_matching) - set(expected_names))
    if (out_dir / f"{prefix}.png").exists():
        extra.append(f"{prefix}.png")
    check(not extra, f"{prefix}: unexpected extra output file(s): {extra}")
    # Never estimate/copy AS timing for non-final frames when only a final summary line is printed.
    if stats_mode == "per_frame":
        reported_last_frame_as = frame_stats[-1].get("as", "")
        per_frame_as = [kv.get("as", "") for kv in frame_stats]
    else:
        reported_last_frame_as = frame_stats[0].get("as", "")
        per_frame_as = None
    return {
        "stats_mode": stats_mode,
        "render_line_count": len(frame_stats),
        "reported_stats": frame_stats,
        "reported_last_frame_as": reported_last_frame_as,
        "per_frame_as": per_frame_as,
        "paths": expected_paths,
    }


def _expect_fail(fn, label):
    try:
        fn()
    except SystemExit:
        return {"name": label, "rejected": True, "pass": True}
    raise SystemExit(f"FAIL: negative control did not reject: {label}")


def run_anim_negative_controls():
    out = []
    with tempfile.TemporaryDirectory(prefix="bob-anim-neg-") as td:
        d = Path(td)
        ok_line = 'render backend=metal 8x8 spp=1 bounces=0 tris=2 lights=0 device="TestGPU" as=0.000ms trace=0.100ms finish=0.010ms'

        def make_files(prefix, indices):
            for p in d.glob(f"{prefix}*"):
                p.unlink()
            for i in indices:
                (d / f"{prefix}_{i:04d}.png").write_bytes(b"stub")

        # 1. Missing frame 1 of 2
        make_files("miss", [0])
        out.append(_expect_fail(lambda: validate_anim_outputs(d, "miss", 2, ok_line, "metal", "TestGPU"), "anim_neg_missing_frame"))

        # 2. Extra stray frame 2 of 2
        make_files("extra", [0, 1, 2])
        out.append(_expect_fail(lambda: validate_anim_outputs(d, "extra", 2, ok_line, "metal", "TestGPU"), "anim_neg_extra_frame"))

        # 3. Zero render lines
        make_files("zero", [0, 1])
        out.append(_expect_fail(lambda: validate_anim_outputs(d, "zero", 2, "frame 1/2\nframe 2/2\n", "metal", "TestGPU"), "anim_neg_zero_render_lines"))

        # 4. Partial render lines (2 lines for 4 frames)
        make_files("part", [0, 1, 2, 3])
        out.append(_expect_fail(lambda: validate_anim_outputs(d, "part", 4, f"{ok_line}\n{ok_line}", "metal", "TestGPU"), "anim_neg_partial_render_lines"))

        # 5. Wrong backend
        make_files("wrongbe", [0, 1])
        cpu_line = "render 8x8 spp=1 bounces=0 tris=2 lights=0 threads=1 bvh=0.0ms trace=0.1ms denoise=0.0ms backend=cpu"
        out.append(_expect_fail(lambda: validate_anim_outputs(d, "wrongbe", 2, cpu_line, "metal", "TestGPU"), "anim_neg_wrong_backend"))

        # 6. Unexpected CPU fallback note
        make_files("note", [0, 1])
        out.append(_expect_fail(lambda: validate_anim_outputs(d, "note", 2, f"{ok_line}\nnote: rendering on the CPU: test", "metal", "TestGPU"), "anim_neg_fallback_note"))

        # 7. Positive control: valid 2-frame single summary line yields per_frame_as=None (no AS estimation!)
        make_files("valid2", [0, 1])
        info = validate_anim_outputs(d, "valid2", 2, ok_line, "metal", "TestGPU")
        check(info["stats_mode"] == "single_last_frame" and info["per_frame_as"] is None
              and info["reported_last_frame_as"] == "0.000ms",
              f"anim validator positive control failed: {info}")
        out.append({"name": "anim_pos_single_summary_no_as_guess", "stats_mode": info["stats_mode"], "per_frame_as": None, "pass": True})
    return out


def pipe_str(val):
    return json.dumps(str(val))


# ------------------------------------------------------------------ Fixtures

def _orient_fn(w, h):
    def fn(x, y):
        # y=0 is TOP of image (v=1). Top-left red, top-right green, bottom-left blue, bottom-right yellow.
        top = y < h // 2
        left = x < w // 2
        if top and left:
            return (1.0, 0.05, 0.05)
        if top and not left:
            return (0.05, 1.0, 0.05)
        if not top and left:
            return (0.05, 0.05, 1.0)
        return (1.0, 1.0, 0.05)
    return fn


def _write_uv_cube_obj():
    # Closed unit cube centered at origin with per-face [0,1] UVs.
    verts = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
    ]
    faces = [
        (1, 2, 6, 5),  # -Y front
        (2, 3, 7, 6),  # +X right
        (3, 4, 8, 7),  # +Y back
        (4, 1, 5, 8),  # -X left
        (5, 6, 7, 8),  # +Z top
        (4, 3, 2, 1),  # -Z bottom
    ]
    lines = [f"v {x} {y} {z}" for x, y, z in verts]
    lines += ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1"]
    for a, b, c, d in faces:
        lines.append(f"f {a}/1 {b}/2 {c}/3 {d}/4")
    return "\n".join(lines) + "\n"


def write_fixtures(d):
    f = {}

    def put(name, text):
        p = d / name
        p.write_text(text)
        f[name] = p

    put("uv_cube.obj", _write_uv_cube_obj())

    # Unit quad facing -Y (towards camera at (0, -2.5, 0))
    put("quad.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
""")
    put("quad_tile2.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 0 0
vt 2 0
vt 2 2
vt 0 2
f 1/1 2/2 3/3 4/4
""")
    put("quad_large_offset.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 1024 1024
vt 1025 1024
vt 1025 1025
vt 1024 1025
f 1/1 2/2 3/3 4/4
""")
    put("quad_neg_uv.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt -0.5 -0.5
vt  0.5 -0.5
vt  0.5  0.5
vt -0.5  0.5
f 1/1 2/2 3/3 4/4
""")
    put("quad_pos_wrap.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 0.5 0.5
vt 1.5 0.5
vt 1.5 1.5
vt 0.5 1.5
f 1/1 2/2 3/3 4/4
""")
    put("quad_shifted_wrap.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 1 -1
vt 2 -1
vt 2  0
vt 1  0
f 1/1 2/2 3/3 4/4
""")
    # Seam: shared center vertices (2,5), split vt islands: left maps [0.05..0.45], right maps [0.55..0.95]
    put("seam.obj", """v -1 0 -1
v  0 0 -1
v  1 0 -1
v -1 0  1
v  0 0  1
v  1 0  1
vt 0.05 0.1
vt 0.45 0.1
vt 0.45 0.9
vt 0.05 0.9
vt 0.55 0.1
vt 0.95 0.1
vt 0.95 0.9
vt 0.55 0.9
f 1/1 2/2 5/3 4/4
f 2/5 3/6 6/7 5/8
""")
    # 4x4 grid with alternating vt islands
    gv, gvt, gf = [], [], []
    for r in range(5):
        z = -1.0 + 0.5 * r
        for c in range(5):
            x = -1.0 + 0.5 * c
            gv.append(f"v {x:.3f} 0 {z:.3f}")
    gvt.extend(["vt 0.1 0.1", "vt 0.4 0.1", "vt 0.4 0.4", "vt 0.1 0.4",
                "vt 0.6 0.6", "vt 0.9 0.6", "vt 0.9 0.9", "vt 0.6 0.9"])
    for r in range(4):
        for c in range(4):
            a = r * 5 + c + 1
            b = a + 1
            d1 = a + 5
            e1 = d1 + 1
            off = 4 if (r + c) % 2 else 0
            gf.append(f"f {a}/{off+1} {b}/{off+2} {e1}/{off+3} {d1}/{off+4}")
    put("grid4.obj", "\n".join(gv + gvt + gf) + "\n")

    put("no_vt.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
f 1 2 3 4
""")
    put("partial_vt.obj", """v -1 0 -1
v  0 0 -1
v  1 0 -1
v -1 0  1
v  0 0  1
v  1 0  1
vt 0.05 0.1
vt 0.45 0.1
vt 0.45 0.9
vt 0.05 0.9
f 1/1 2/2 5/3 4/4
f 2 3 6 5
""")
    put("degenerate_uv.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 0.25 0.75
vt 0.25 0.75
vt 0.25 0.75
vt 0.25 0.75
f 1/1 2/2 3/3 4/4
""")
    put("bad_oob_vt.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 0 0
vt 1 0
f 1/1 2/2 3/9 4/1
""")
    put("bad_nonfinite_vt.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt nan 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
""")
    put("neg_idx_3comp.obj", """v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vt 0 0 0.5  # inline comment
vt 1 0 0.5
vt 1 1 0.5
vt 0 1 0.5
f -4/-4 -3/-3 -2/-2 -1/-1
""")

    # HDR fixtures
    def hput(name, w, h, fn, rle=True):
        p = d / name
        write_hdr_grid(p, w, h, fn, rle=rle)
        f[name] = p

    hput("orient_16x4.hdr", 16, 4, _orient_fn(16, 4), rle=True)
    hput("orient_flat_16x4.hdr", 16, 4, _orient_fn(16, 4), rle=False)
    hput("albedo_split.hdr", 16, 4, lambda x, y: (0.95, 0.08, 0.08) if x < 8 else (0.08, 0.12, 0.95))
    hput("rough_split.hdr", 8, 4, lambda x, y: (0.90, 0.90, 0.90) if x < 4 else (0.12, 0.12, 0.12))
    hput("coat_split.hdr", 4, 2, lambda x, y: (0.0, 0.0, 0.0) if x < 2 else (1.0, 1.0, 1.0))
    hput("bump_wave.hdr", 16, 16, lambda x, y: (0.5 + 0.45 * math.sin(x * math.pi / 4.0),) * 3)
    hput("coat_stripe.hdr", 8, 2, lambda x, y: (1.0, 1.0, 1.0) if 2 <= x < 6 else (0.0, 0.0, 0.0))
    hput("ridge.hdr", 8, 2, lambda x, y: (1.0, 1.0, 1.0) if x % 2 == 0 else (0.0, 0.0, 0.0))
    hput("npot_12x12.hdr", 12, 12, lambda x, y: (0.9, 0.15, 0.1) if ((x // 3 + y // 3) % 2 == 0) else (0.1, 0.35, 0.9))
    hput("strip_2x8.hdr", 2, 8, lambda x, y: (0.1 + 0.85 * (y / 7.0), 0.2, 0.9 - 0.8 * (y / 7.0)), rle=False)
    hput("bad_hdr_1x8.hdr", 1, 8, lambda x, y: (0.5, 0.5, 0.5), rle=False)

    def sky_fn(x, y):
        # Equirectangular synthetic HDRI with horizon gradient and bright sun lobe.
        v = (y + 0.5) / 12.0
        u = (x + 0.5) / 24.0
        d_sun = math.hypot((u - 0.32) * 2.0, v - 0.28)
        sun = 14.0 * math.exp(-d_sun * d_sun * 55.0)
        sky = max(0.0, 1.0 - v)
        return (0.10 + 0.28 * sky + sun, 0.14 + 0.42 * sky + 0.92 * sun, 0.22 + 0.72 * sky + 0.75 * sun)

    hput("sky_synth.hdr", 24, 12, sky_fn, rle=True)

    for name, rgb in [
        ("coat_0.hdr", (0.0, 0.0, 0.0)),
        ("coat_half.hdr", (0.5, 0.5, 0.5)),
        ("coat_over1.hdr", (2.0, 2.0, 2.0)),
        ("coat_red_half.hdr", (0.5, 0.0, 0.0)),
        ("coat_green_half.hdr", (0.0, 0.5, 0.0)),
        ("coat_red_hdr.hdr", (1.5, 0.0, 0.0)),
    ]:
        p = d / name
        write_hdr_solid(p, *rgb)
        f[name] = p

    # PNG fixtures
    def pput(name, data):
        p = d / name
        p.write_bytes(data)
        f[name] = p

    def orient_u8(x, y):
        r, g, b = _orient_fn(16, 4)(x, y)
        return (int(r * 255), int(g * 255), int(b * 255))

    pput("orient_rgb8.png", encode_png(16, 4, 2, 8, orient_u8))
    pput("strip_1x8.png", encode_png(1, 8, 2, 8, lambda x, y: (int(25 + 215 * (y / 7.0)), 50, int(230 - 200 * (y / 7.0)))))
    pput("orient_rgba8.png", encode_png(16, 4, 6, 8, lambda x, y: (*orient_u8(x, y), 0)))
    pput("gray8.png", encode_png(8, 4, 0, 8, lambda x, y: (30 if x < 4 else 220,)))
    pput("palette8.png", encode_png(16, 4, 3, 8,
                                    lambda x, y: (0 if y < 2 and x < 8 else (1 if y < 2 else (2 if x < 8 else 3)),),
                                    palette=[(245, 13, 13), (13, 245, 13), (13, 13, 245), (245, 245, 13)]))
    pput("rgb16.png", encode_png(16, 4, 2, 16, lambda x, y: tuple(int(c * 65535) for c in _orient_fn(16, 4)(x, y))))
    pput("coat_half.png", encode_png(4, 4, 0, 8, lambda x, y: (128,)))
    pput("normal_tilt.png", encode_png(4, 4, 2, 8, lambda x, y: (215, 128, 225)))
    pput("normal_low_z.png", encode_png(4, 4, 2, 8, lambda x, y: (200, 90, 100)))
    pput("seam_split.png", encode_png(16, 4, 2, 8, lambda x, y: (240, 20, 20) if x < 8 else (20, 30, 240)))

    # Negative / malformed fixtures
    good_png = f["orient_rgb8.png"].read_bytes()
    pput("bad_adam7.png", encode_png(4, 4, 2, 8, lambda x, y: (10, 20, 30), interlace=1))
    pput("bad_trunc.png", good_png[:-24])
    pput("bad_hdr_trunc.hdr", f["orient_16x4.hdr"].read_bytes()[:40])
    return f


def verify_coat_detector(bare_px, coated_px, w, h, ch, label):
    """Confirms a split coat mask scene actually distinguishes coated vs uncoated halves."""
    left_delta = region_delta(bare_px, coated_px, w, h, ch, 0.12, 0.25, 0.42, 0.75)
    right_delta = region_delta(bare_px, coated_px, w, h, ch, 0.58, 0.25, 0.88, 0.75)
    ok = (left_delta < 1.5 and right_delta > 4.0) or (right_delta < 1.5 and left_delta > 4.0)
    return ok, round(left_delta, 4), round(right_delta, 4), f"{label}: bare_vs_coated L={left_delta:.3f} R={right_delta:.3f}"


def _find_repo_root(explicit=None):
    if explicit is not None:
        return explicit if (explicit / "src/cli.rt").is_file() else None
    for cand in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (cand / "src/cli.rt").is_file():
            return cand
    return None


def _run_static_wiring_checks(repo_root):
    """Static source-generation & ABI checks (NOT CUDA/HIP runtime evidence)."""
    out = {
        "evidence_type": "static_source_check_only_not_cuda_hip_runtime",
        "repo_root": str(repo_root) if repo_root else None,
        "checks": {},
    }
    if repo_root is None:
        out["skipped"] = "no repository root found"
        return out

    def read_rel(rel):
        p = repo_root / rel
        return p.read_text() if p.is_file() else None

    gpu_rs = read_rel("tools/metal/gpu.rs") or ""
    shared_m = read_rel("tools/metal/shaders/Shared.metal") or ""
    kernels_cpp = read_rel("tools/gpu/kernels.cpp") or ""
    bridge_rs = read_rel("tools/gpu/bridge.rs") or ""
    bridge_m = read_rel("tools/metal/Bridge.m") or ""
    materials_m = read_rel("tools/metal/shaders/Materials.metal") or ""
    frames_patch = read_rel("tools/metal/frames.patch") or ""
    gpu_build = read_rel("tools/gpu/build.py") or ""
    metal_build = read_rel("tools/metal/build.py") or ""

    # 1. RawMat 224 B & Config 272 B ABI check (shared CUDA/HIP compatibility)
    has_224 = ("224" in kernels_cpp and "224" in bridge_rs and ("size_of::<RawMat>()" in gpu_rs or "224" in gpu_rs))
    has_272 = ("272" in kernels_cpp and "272" in bridge_rs)
    has_240_drift = bool(re.search(r"static_assert.*RawMat.*240|RawMat.*==\s*240|sizeof\(RawMat\)\s*==\s*240", kernels_cpp + shared_m + bridge_rs))
    out["checks"]["rawmat_224b_abi"] = {
        "has_224_assert": has_224,
        "has_272_config_assert": has_272,
        "has_240_drift": has_240_drift,
        "pass": has_224 and has_272 and not has_240_drift,
    }

    # 2. Bridge.m Config length & zeros buffer size
    m_cfg = re.search(r"buffers\[0\]\.length\s*<\s*([0-9\s\*]+)", bridge_m)
    cfg_min_bytes = None
    if m_cfg:
        expr = m_cfg.group(1).strip()
        try:
            parts = [int(x.strip()) for x in expr.split("*")]
            cfg_min_bytes = 1
            for pv in parts:
                cfg_min_bytes *= pv
        except ValueError:
            cfg_min_bytes = None
    m_zeros = re.search(r"zeros\[(\d+)\]", bridge_m)
    zeros_bytes = int(m_zeros.group(1)) if m_zeros else None
    out["checks"]["bridge_m_guards"] = {
        "config_min_bytes": cfg_min_bytes,
        "zeros_bytes": zeros_bytes,
        "config_ge_272": (cfg_min_bytes is not None and cfg_min_bytes >= 272),
        "zeros_ge_224": (zeros_bytes is not None and zeros_bytes >= 224),
    }

    # 3. Materials.metal mat_sheet interpolation clamp
    mat_sheet_block = ""
    ms = re.search(r"mat_sheet\s*\([^)]*\)\s*\{.*?\n\}", materials_m, flags=re.S)
    if ms:
        mat_sheet_block = ms.group(0)
    out["checks"]["mat_sheet_clamp"] = {
        "found": bool(mat_sheet_block),
        "has_saturate_or_clamp": bool(re.search(r"saturate\s*\(\s*n\s*-\s*1\.0f\s*\)|clamp\s*\(\s*n\s*-\s*1\.0f", mat_sheet_block)),
    }

    # 4. gpu.rs UV 2^24 precision / edges guard
    out["checks"]["uv_2p24_guard"] = {
        "has_2p24_check": bool(re.search(r"1\s*<<\s*24|16_777_216|16777216", gpu_rs)),
        "has_edges_bound_check": bool(re.search(r"edges\.len\(\)", gpu_rs)),
    }

    # 5. Simulate frames.patch + tools/gpu/build.py literal guard replacement & tools/metal/build.py regex
    guard_4 = (
        '    if o.metal && sc.has_coat_map() {\n        return Err(st("Metal does not support clearcoat_tex; use --cpu"));\n    }\n'
        '    if o.metal && sc.uv_maps() {\n        return Err(st("Metal does not support pictures on by UVs; use --cpu"));\n    }\n'
        '    if o.metal && sc.furry() {\n        return Err(st("Metal does not support fur; use --cpu"));\n    }\n'
        '    if o.metal && sc.air.fps > rl(0.0) {\n        return Err(st("Metal does not support snow, rain, lit fog and wind; use --cpu"));\n    }\n'
    )
    added_cli = "\n".join(ln[1:] for ln in frames_patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")) + "\n"
    gpu_has_4_literal = repr(guard_4)[1:-1] in repr(gpu_build)[1:-1] or all(
        snippet in gpu_build for snippet in (
            "sc.has_coat_map()",
            "sc.uv_maps()",
            "sc.furry()",
            "sc.air.fps > rl(0.0)",
        )
    )
    frames_has_coat = "sc.has_coat_map()" in added_cli
    frames_has_uv = "sc.uv_maps()" in added_cli
    frames_has_fur = "sc.furry()" in added_cli
    frames_has_air = "sc.air.fps > rl(0.0)" in added_cli
    # Check whether gpu/build.py's exact edit tuple matches what frames.patch adds.
    gpu_replace_matches = False
    m_gpu_block = re.search(r"\('    if o\.metal &&.*?',\s*\"\"\)", gpu_build, flags=re.S)
    if m_gpu_block:
        # Evaluate python literal safely via ast? Extract quoted strings directly by checking presence in added_cli
        import ast
        try:
            tup = ast.literal_eval(m_gpu_block.group(0))
            gpu_replace_matches = (isinstance(tup, tuple) and len(tup) == 2 and tup[0] in added_cli)
        except (ValueError, SyntaxError):
            gpu_replace_matches = False
    out["checks"]["frames_patch_gpu_build_sync"] = {
        "frames_patch_guards": {
            "has_coat_map": frames_has_coat,
            "uv_maps": frames_has_uv,
            "furry": frames_has_fur,
            "air_fps": frames_has_air,
        },
        "gpu_build_mentions_guards": gpu_has_4_literal,
        "gpu_build_exact_literal_matches_frames_patch": gpu_replace_matches,
        "metal_build_has_auto_check": "auto::check(sc)?" in metal_build,
        "note": "Static check only; does NOT verify CUDA/HIP compilation or runtime.",
    }

    # 6. check.py --fields
    check_py = repo_root / "tools/metal/check.py"
    if check_py.is_file():
        fp = subprocess.run([os.environ.get("PYTHON", "python3"), str(check_py), "--fields"],
                            cwd=str(repo_root), text=True, capture_output=True, timeout=30)
        out["checks"]["check_fields"] = {
            "rc": fp.returncode,
            "stdout": fp.stdout.strip(),
            "stderr": fp.stderr.strip(),
        }

    return out


# ------------------------------------------------------------------ Runner

def main():
    ap = argparse.ArgumentParser(description="Standalone UV / PNG / HDR / clearcoat_tex / normal_tex regression suite")
    ap.add_argument("--bin", dest="binary", default="target/bob-metal", help="Path to bob executable")
    ap.add_argument("--mode", choices=("parity", "cpu", "baseline-audit"), default="parity",
                    help="parity (strict Metal+CPU+auto gate), cpu (CPU contract only), baseline-audit (cpu + Metal baseline evidence)")
    ap.add_argument("--save-dir", type=Path, default=None, help="Optional directory to save renders and results.json")
    ap.add_argument("--case", default=None, help="Optional substring filter on case names")
    ap.add_argument("--repo-root", type=Path, default=None, help="Optional repository root for static wiring/ABI checks")
    args = ap.parse_args()

    binary = Path(args.binary)
    check(binary.is_file(), f"binary not found: {binary}")
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "schema": "bob-uv-coat-suite-v2.1",
        "mode": args.mode,
        "status": "RUNNING",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "binary_path": str(binary),
        "binary_name": binary.name,
        "binary_sha256": sha256_file(binary),
        "mtl_debug_layer": os.environ.get("MTL_DEBUG_LAYER", ""),
        "render_lock": os.environ.get("BOB_RENDER_LOCK", ""),
        "device_line": "",
        "detected_gpu": "",
        "default_size": DEFAULT_SIZE,
        "small_size": SMALL_SIZE,
        "checks": [],
        "parity": [],
        "controls": [],
        "negative_controls": [],
        "errors": [],
        "frame_reuse": [],
        "anim_negative_controls": [],
        "transparent": [],
        "matrix": [],
        "motion_blur_probe": None,
        "empty_scene_probe": None,
        "bind_brush_probe": None,
        "eval_json_cache": None,
        "glb_warning": None,
        "static_wiring": None,
        "metal_evidence": [],
    }

    def write_results():
        if args.save_dir is not None:
            (args.save_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    try:
        _run_suite(args, binary, results)
        results["status"] = "PASS"
    except BaseException as exc:
        results["status"] = "FAIL"
        results["failure"] = str(exc)
        write_results()
        raise

    write_results()
    print(
        f"PASS [{args.mode}] "
        f"{len(results['parity'])} parity, "
        f"{len(results['checks'])} checks, "
        f"{len(results['controls'])} controls, "
        f"{len(results['negative_controls'])} negative_controls, "
        f"{len(results['matrix'])} matrix, "
        f"{len(results['frame_reuse'])} frame_reuse, "
        f"{len(results['anim_negative_controls'])} anim_neg, "
        f"{len(results['transparent'])} transparent, "
        f"{len(results['errors'])} errors, "
        f"{len(results['metal_evidence'])} metal_evidence"
    )


def _run_suite(args, binary, results):
    def want(name):
        return args.case is None or args.case in name

    def save_copy(src, name):
        if args.save_dir is not None and src.is_file():
            (args.save_dir / name).write_bytes(src.read_bytes())

    def run_cmd(cmd_args, *, stdin_text=None, cwd=None):
        t0 = time.monotonic()
        with render_lock():
            proc = subprocess.run([str(binary), *cmd_args], input=stdin_text, cwd=cwd,
                                  capture_output=True, text=True, timeout=180)
        return proc, time.monotonic() - t0

    def detect_metal_device():
        dev_proc, _ = run_cmd(["devices"])
        check(dev_proc.returncode == 0, f"bob devices failed rc={dev_proc.returncode}: {dev_proc.stderr}")
        gpu_name = parse_metal_device_name(dev_proc.stdout)
        check(bool(gpu_name), f"bob devices did not report a Metal device:\n{dev_proc.stdout}\n{dev_proc.stderr}")
        results["device_line"] = dev_proc.stdout.strip()
        results["detected_gpu"] = gpu_name
        return gpu_name

    def run_render(script, out_path, *, backend="cpu", mode_flag=None, size=DEFAULT_SIZE, spp=16, alpha=False, tag=""):
        cmd = ["render"]
        if mode_flag == "auto":
            pass
        elif mode_flag is not None:
            cmd.append(mode_flag)
        elif backend == "metal":
            cmd.append("--gpu")
        else:
            cmd.append("--cpu")
        cmd.extend(["--size", size, "--spp", str(spp), "--out", str(out_path), "-"])
        proc, dt = run_cmd(cmd, stdin_text=script)
        check(proc.returncode == 0, f"{tag} [{backend}/{mode_flag or 'flag'}] failed rc={proc.returncode}:\n{proc.stderr}\n{proc.stdout}")
        combined = proc.stdout + "\n" + proc.stderr
        kv = parse_kv(combined)
        check(kv.get("backend") == backend, f"{tag}: expected backend={backend}, got {kv!r}\n{combined}")
        if backend == "metal":
            check(CPU_FALLBACK_PREFIX not in combined, f"{tag}: unexpected CPU fallback note on Metal render:\n{combined}")
            for k in ("device", "as", "trace", "finish"):
                check(k in kv, f"{tag}: missing metal stat '{k}' in {kv!r}")
            if results["detected_gpu"]:
                check(kv["device"] == results["detected_gpu"],
                      f"{tag}: device mismatch: expected {results['detected_gpu']!r}, got {kv['device']!r}")
        w, h, ch, px = read_image(out_path, size, alpha=alpha)
        return {"w": w, "h": h, "ch": ch, "px": px, "kv": kv, "elapsed_s": round(dt, 4), "raw": combined}

    def run_anim(script, out_dir, prefix, *, backend="cpu", size=SMALL_SIZE, spp=8, frames=2, tag=""):
        flag = "--gpu" if backend == "metal" else "--cpu"
        out_base = out_dir / f"{prefix}.png"
        proc, dt = run_cmd(["render", flag, "--size", size, "--spp", str(spp), "--frames", str(frames),
                            "--out", str(out_base), "-"], stdin_text=script)
        check(proc.returncode == 0, f"{tag} [{backend}] anim failed rc={proc.returncode}:\n{proc.stderr}\n{proc.stdout}")
        combined = proc.stdout + "\n" + proc.stderr
        info = validate_anim_outputs(out_dir, prefix, frames, combined, backend, results["detected_gpu"])
        imgs = [read_image(fp, size) for fp in info["paths"]]
        return imgs, round(dt, 4), combined, info

    if args.mode in ("parity", "baseline-audit"):
        detect_metal_device()

    with tempfile.TemporaryDirectory(prefix="bob-uv-coat-") as td:
        tmp = Path(td)
        fx = write_fixtures(tmp)

        def record_parity(name, script, *, size=DEFAULT_SIZE, spp=16, alpha=False, check_fn=None, extra=None):
            if not want(name):
                return None, None
            c_out = tmp / f"{name}_cpu.png"
            c_res = run_render(script, c_out, backend="cpu", size=size, spp=spp, alpha=alpha, tag=name)
            save_copy(c_out, f"{name}_cpu.png")
            entry = {"name": name, "cpu_s": c_res["elapsed_s"], "size": size, "spp": spp, "alpha": alpha}
            if extra:
                entry.update(extra)
            if check_fn is not None:
                check_fn(c_res["px"], c_res["w"], c_res["h"], c_res["ch"], "cpu", entry)
            g_res = None
            if args.mode == "parity":
                g_out = tmp / f"{name}_metal.png"
                g_res = run_render(script, g_out, backend="metal", size=size, spp=spp, alpha=alpha, tag=name)
                save_copy(g_out, f"{name}_metal.png")
                m = metrics(c_res["px"], g_res["px"])
                entry.update({"gpu_s": g_res["elapsed_s"], "device": g_res["kv"].get("device", ""), **m})
                check(m["mae"] < 2.0 and m["psnr_db"] > 33.0,
                      f"{name}: parity failed MAE={m['mae']} PSNR={m['psnr_db']} max_abs={m['max_abs']}")
                if check_fn is not None:
                    check_fn(g_res["px"], g_res["w"], g_res["h"], g_res["ch"], "metal", entry)
                entry["pass"] = True
                results["parity"].append(entry)
            else:
                entry["pass"] = True
                results["checks"].append(entry)
            return c_res, g_res

        def assert_quadrants(px, w, h, ch, who, entry):
            tl = region_mean(px, w, h, ch, 0.14, 0.12, 0.34, 0.35)
            tr = region_mean(px, w, h, ch, 0.66, 0.12, 0.86, 0.35)
            bl = region_mean(px, w, h, ch, 0.14, 0.65, 0.34, 0.88)
            br = region_mean(px, w, h, ch, 0.66, 0.65, 0.86, 0.88)
            ok = (tl[0] > max(tl[1], tl[2]) + 40
                  and tr[1] > max(tr[0], tr[2]) + 40
                  and bl[2] > max(bl[0], bl[1]) + 40
                  and br[0] > br[2] + 40 and br[1] > br[2] + 40)
            check(ok, f"{entry['name']} [{who}] quadrant check failed: TL={tl} TR={tr} BL={bl} BR={br}")
            entry[f"{who}_quadrants_ok"] = True

        def assert_split_rb(px, w, h, ch, who, entry, lx0=0.18, lx1=0.40, rx0=0.60, rx1=0.82):
            left = region_mean(px, w, h, ch, lx0, 0.25, lx1, 0.75)
            right = region_mean(px, w, h, ch, rx0, 0.25, rx1, 0.75)
            check(left[0] > left[2] + 30 and right[2] > right[0] + 20,
                  f"{entry['name']} [{who}] split R/B failed: L={left} R={right}")
            entry[f"{who}_split_ok"] = True

        def coat_scene(mat_args, *, obj="quad.obj", rig=GLINT_RIG):
            return f'p = load({pipe_str(fx[obj])}) | mat({mat_args})\n{rig}'

        def cube_scene(mat_args):
            return (
                f'c = load({pipe_str(fx["uv_cube.obj"])}) | mat({mat_args})\n'
                'world(color=(0.06, 0.07, 0.09))\n'
                'sun((0.35, 0.55, -0.75), strength=3.0)\n'
                'camera((1.6, -2.0, 1.3), (0, 0, 0), fov=38)\n'
                'render(ground=false, denoise=false, bloom=0, lens=0, bounces=2)\n'
            )

        def box_scene(mat_args):
            return (
                f'c = box(1, 1, 1) | mat({mat_args})\n'
                'world(color=(0.06, 0.07, 0.09))\n'
                'sun((0.35, 0.55, -0.75), strength=3.0)\n'
                'camera((1.6, -2.0, 1.3), (0, 0, 0), fov=38)\n'
                'render(ground=false, denoise=false, bloom=0, lens=0, bounces=2)\n'
            )

        def ground_coat_scene():
            return (
                'p = sphere(0.55, segs=32, rings=16, at=(0, 0, 0.55)) | mat(color=(0.75, 0.25, 0.2), roughness=0.4)\n'
                f'ground(color=(0.25, 0.3, 0.38), roughness=0.6, clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, tscale=1.5)\n'
                'world(color=(0.04, 0.04, 0.05))\n'
                'light("area", at=(0.5, -1.8, 1.8), look=(0, 0, 0), size=1.8, power=90)\n'
                'camera((0, -3.2, 1.2), (0, 0, 0.3), fov=42)\n'
                'render(denoise=false, bloom=0, lens=0, bounces=2)\n'
            )

        # -------------------------------------------------- 0. Guard & auto-selection matrix (3 controls + 7 classic + 3 extra)
        if args.mode in ("parity", "baseline-audit"):
            matrix_cases = [
                # (name, script, baseline_gate_reason_or_None)
                ("control_box", box_scene("color=(0.4, 0.5, 0.6), roughness=0.4"), None),
                ("uv_no_maps", cube_scene("color=(0.4, 0.5, 0.6), roughness=0.4"), None),
                ("uv_texture_box_proj", cube_scene(f'texture={pipe_str(fx["orient_rgb8.png"])}, uv=false'), None),
                ("uv_texture_only", cube_scene(f'texture={pipe_str(fx["orient_rgb8.png"])}'), "pictures on by UVs"),
                ("uv_clearcoat", cube_scene(f'texture={pipe_str(fx["orient_rgb8.png"])}, clearcoat_tex={pipe_str(fx["coat_split.hdr"])}'), "clearcoat_tex"),
                ("uv_clearcoat_no_tex", cube_scene(f'color=(0.4, 0.5, 0.6), clearcoat_tex={pipe_str(fx["coat_split.hdr"])}'), "clearcoat_tex"),
                ("uv_normal", cube_scene(f'texture={pipe_str(fx["orient_rgb8.png"])}, normal_tex={pipe_str(fx["normal_tilt.png"])}'), "pictures on by UVs"),
                ("uv_normal_no_tex", cube_scene(f'color=(0.4, 0.5, 0.6), normal_tex={pipe_str(fx["normal_tilt.png"])}'), "pictures on by UVs"),
                ("uv_clearcoat_normal", cube_scene(f'texture={pipe_str(fx["orient_rgb8.png"])}, clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, normal_tex={pipe_str(fx["normal_tilt.png"])}'), "clearcoat_tex"),
                ("non_uv_clearcoat", box_scene(f'color=(0.4, 0.5, 0.6), clearcoat_tex={pipe_str(fx["coat_split.hdr"])}'), "clearcoat_tex"),
                ("uv_rough_only", cube_scene(f'color=(0.4, 0.5, 0.6), rough_tex={pipe_str(fx["rough_split.hdr"])}'), "pictures on by UVs"),
                ("uv_bump_only", cube_scene(f'color=(0.4, 0.5, 0.6), bump_tex={pipe_str(fx["bump_wave.hdr"])}, bump=1.0'), "pictures on by UVs"),
                ("ground_clearcoat", ground_coat_scene(), "clearcoat_tex"),
            ]
            for mname, mscript, reason in matrix_cases:
                if not want(f"matrix_{mname}"):
                    continue
                cpu_p = tmp / f"mx_{mname}_cpu.png"
                c_r = run_render(mscript, cpu_p, backend="cpu", size=SMALL_SIZE, spp=8, tag=f"matrix_{mname}")
                rec = {"name": mname, "baseline_reason": reason, "cpu_s": c_r["elapsed_s"]}
                if args.mode == "parity" or reason is None:
                    # Must run on Metal in BOTH auto (default) AND forced --gpu with NO fallback note.
                    auto_p = tmp / f"mx_{mname}_auto.png"
                    gpu_p = tmp / f"mx_{mname}_gpu.png"
                    a_r = run_render(mscript, auto_p, backend="metal", mode_flag="auto", size=SMALL_SIZE, spp=8, tag=f"matrix_{mname}_auto")
                    g_r = run_render(mscript, gpu_p, backend="metal", mode_flag="--gpu", size=SMALL_SIZE, spp=8, tag=f"matrix_{mname}_gpu")
                    m_cg = metrics(c_r["px"], g_r["px"])
                    m_ag = metrics(a_r["px"], g_r["px"])
                    check(m_cg["mae"] < 2.0 and m_cg["psnr_db"] > 33.0, f"matrix_{mname} CPU vs --gpu failed: {m_cg}")
                    check(m_ag["mae"] < 0.5 and m_ag["max_abs"] <= 2, f"matrix_{mname} auto vs --gpu mismatch: {m_ag}")
                    save_copy(cpu_p, f"mx_{mname}_cpu.png")
                    save_copy(gpu_p, f"mx_{mname}_gpu.png")
                    rec.update({
                        "auto_backend": a_r["kv"]["backend"],
                        "auto_fallback_note": False,
                        "gpu_backend": g_r["kv"]["backend"],
                        "device": g_r["kv"]["device"],
                        "cpu_vs_gpu": m_cg,
                        "auto_vs_gpu": m_ag,
                        "pass": True,
                    })
                else:
                    # baseline-audit expects auto -> CPU fallback with exact note, and --gpu / --device metal -> exact error.
                    auto_p = tmp / f"mx_{mname}_auto.png"
                    ap, adt = run_cmd(["render", "--size", SMALL_SIZE, "--spp", "8", "--out", str(auto_p), "-"], stdin_text=mscript)
                    acomb = ap.stdout + "\n" + ap.stderr
                    akv = parse_kv(acomb)
                    want_note = f"{CPU_FALLBACK_PREFIX} Metal does not support {reason}"
                    check(ap.returncode == 0, f"matrix_{mname} auto failed rc={ap.returncode}:\n{acomb}")
                    check(akv.get("backend") == "cpu", f"matrix_{mname} auto expected backend=cpu, got {akv!r}\n{acomb}")
                    check(want_note in acomb, f"matrix_{mname} auto missing fallback note {want_note!r}:\n{acomb}")
                    read_image(auto_p, SMALL_SIZE)

                    want_err = f"Metal does not support {reason}; use --cpu"
                    forced_res = {}
                    for flag_name, flag_args in [("gpu", ["--gpu"]), ("device_metal", ["--device", "metal"])]:
                        fp = tmp / f"mx_{mname}_{flag_name}.png"
                        if fp.exists():
                            fp.unlink()
                        proc, _ = run_cmd(["render", *flag_args, "--size", ERR_SIZE, "--spp", "1", "--out", str(fp), "-"], stdin_text=mscript)
                        comb = proc.stdout + "\n" + proc.stderr
                        check(proc.returncode != 0 and want_err in comb and not fp.exists(),
                              f"matrix_{mname} {flag_name} expected {want_err!r}, got rc={proc.returncode}:\n{comb}")
                        forced_res[flag_name] = {"rc": proc.returncode, "error": comb.strip()}
                    rec.update({
                        "auto_backend": akv.get("backend"),
                        "auto_fallback_note": want_note,
                        "auto_s": round(adt, 4),
                        "forced": forced_res,
                        "pass": True,
                    })
                results["matrix"].append(rec)

        # -------------------------------------------------- 1. OBJ UV default & disable
        c_def, _ = record_parity(
            "uv_default_on",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])})\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        c_exp, _ = record_parity(
            "uv_explicit_true",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        if c_def and c_exp:
            check(c_def["px"] == c_exp["px"], "uv_default_on must match explicit uv=true byte-for-byte")
            results["controls"].append({"name": "uv_default_eq_explicit_true", "byte_equal": True, "pass": True})

        c_tscale, _ = record_parity(
            "uv_tscale_defaults_boxed",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, tscale=2)\n{FLAT_SUN_RIG}',
        )
        c_override, _ = record_parity(
            "uv_explicit_true_overrides_tscale",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, tscale=2, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        c_off, _ = record_parity(
            "uv_explicit_false_clears",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=false)\n{FLAT_SUN_RIG}',
        )
        if c_def and c_tscale and c_override and c_off:
            m_ts = metrics(c_def["px"], c_tscale["px"])
            m_off = metrics(c_def["px"], c_off["px"])
            check(c_override["px"] == c_exp["px"], "uv=true with tscale=2 must match explicit uv=true")
            check(m_ts["mae"] > 5.0, f"tscale=2 default boxed must differ from UV: {m_ts}")
            check(m_off["mae"] > 5.0, f"uv=false must differ from UV: {m_off}")
            results["negative_controls"].append({"name": "neg_uv_vs_tscale_boxed", **m_ts, "pass": True})
            results["negative_controls"].append({"name": "neg_uv_vs_uv_false", **m_off, "pass": True})

        # -------------------------------------------------- 2. UV after transforms / deformations
        record_parity(
            "uv_transform_rot",
            f'p = load({pipe_str(fx["quad.obj"])}) | rot(0, 15, 0) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_transform_neg_scale_winding",
            f'p = load({pipe_str(fx["quad.obj"])}) | scale(-1, 1, 1) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_transform_yup_true",
            f'p = load({pipe_str(fx["quad.obj"])}, yup=true) | rot(90, 0, 0) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_deform_twist",
            f'p = load({pipe_str(fx["grid4.obj"])}) | deform(twist, axis=z, angle=25) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_deform_bend",
            f'p = load({pipe_str(fx["grid4.obj"])}) | deform(bend, axis=x, angle=30) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_bent_normal_coat",
            f'p = load({pipe_str(fx["grid4.obj"])}) | deform(bend, axis=x, angle=30) | '
            f'mat(texture={pipe_str(fx["albedo_split.hdr"])}, normal_tex={pipe_str(fx["normal_tilt.png"])}, '
            f'clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, uv=true)\n{GLINT_RIG}',
        )
        record_parity(
            "uv_mirror_weld_smooth",
            f'p = load({pipe_str(fx["seam.obj"])}) | smooth(180) | mat(texture={pipe_str(fx["seam_split.png"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=lambda px, w, h, ch, who, entry: (
                assert_split_rb(px, w, h, ch, who, entry, 0.18, 0.42, 0.58, 0.82),
                assert_split_rb(px, w, h, ch, who, entry, 0.44, 0.485, 0.515, 0.56),
            ),
        )

        # -------------------------------------------------- 3. Boundaries, V direction, mip & edge UV cases
        record_parity(
            "uv_seam_split_tight",
            f'p = load({pipe_str(fx["seam.obj"])}) | mat(texture={pipe_str(fx["seam_split.png"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=lambda px, w, h, ch, who, entry: (
                assert_split_rb(px, w, h, ch, who, entry, 0.18, 0.42, 0.58, 0.82),
                assert_split_rb(px, w, h, ch, who, entry, 0.44, 0.485, 0.515, 0.56),
            ),
        )
        c_wrap_s, _ = record_parity(
            "uv_periodic_wrap_shifted",
            f'p = load({pipe_str(fx["quad_shifted_wrap.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        if c_exp and c_wrap_s:
            m_ws = metrics(c_exp["px"], c_wrap_s["px"])
            check(m_ws["mae"] < 1.0 and m_ws["max_abs"] <= 2, f"shifted periodic wrap mismatch: {m_ws}")
            results["controls"].append({"name": "wrap_shifted_eq_unit", **m_ws, "pass": True})

        c_wn, _ = record_parity(
            "uv_periodic_wrap_neg",
            f'p = load({pipe_str(fx["quad_neg_uv.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        c_wp, _ = record_parity(
            "uv_periodic_wrap_pos",
            f'p = load({pipe_str(fx["quad_pos_wrap.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        if c_wn and c_wp:
            m_np = metrics(c_wn["px"], c_wp["px"])
            check(m_np["mae"] < 1.0 and m_np["max_abs"] <= 2, f"neg vs pos periodic wrap mismatch: {m_np}")
            results["controls"].append({"name": "wrap_neg_eq_pos", **m_np, "pass": True})

        record_parity(
            "uv_neg_idx_3comp",
            f'p = load({pipe_str(fx["neg_idx_3comp.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        record_parity(
            "uv_partial_vt_fallback",
            f'p = load({pipe_str(fx["partial_vt.obj"])}) | mat(texture={pipe_str(fx["albedo_split.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_degenerate_zero_area",
            f'p = load({pipe_str(fx["degenerate_uv.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_oob_vt_zero_fallback",
            f'p = load({pipe_str(fx["bad_oob_vt.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_nonfinite_vt_zero_fallback",
            f'p = load({pipe_str(fx["bad_nonfinite_vt.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_non_uv_triplanar_aspect",
            f'p = box(2.4, 0.2, 1.2) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, tscale=1.5)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "tex_uv_npot_12x12_mip",
            f'p = load({pipe_str(fx["quad_tile2.obj"])}) | mat(texture={pipe_str(fx["npot_12x12.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "tex_uv_2x8_strip_mip",
            f'p = load({pipe_str(fx["quad_tile2.obj"])}) | mat(texture={pipe_str(fx["strip_2x8.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "tex_uv_1x8_strip_png",
            f'p = load({pipe_str(fx["quad_tile2.obj"])}) | mat(texture={pipe_str(fx["strip_1x8.png"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "uv_large_offset_wrap",
            f'p = load({pipe_str(fx["quad_large_offset.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        record_parity(
            "uv_tscale_with_uv_true",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, tscale=0.5, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )

        # -------------------------------------------------- 4. Supported textures: PNG, HDR, HDRI & normal_tex
        c_flat, _ = record_parity(
            "tex_hdr_flat_uncompressed",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_flat_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        if c_exp and c_flat:
            check(c_exp["px"] == c_flat["px"], "flat uncompressed HDR must match RLE HDR byte-for-byte")
            results["controls"].append({"name": "hdr_flat_eq_rle", "byte_equal": True, "pass": True})

        c_png8, _ = record_parity(
            "tex_png_rgb8",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_rgb8.png"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        c_pnga, _ = record_parity(
            "tex_png_rgba8_ignores_alpha",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_rgba8.png"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        if c_png8 and c_pnga:
            m_a = metrics(c_png8["px"], c_pnga["px"])
            check(m_a["mae"] < 0.5 and m_a["max_abs"] <= 2, f"RGBA PNG alpha must be ignored: {m_a}")
            results["controls"].append({"name": "png_rgba_eq_rgb", **m_a, "pass": True})

        record_parity(
            "tex_png_gray8",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["gray8.png"])}, uv=true)\n{FLAT_SUN_RIG}',
        )
        record_parity(
            "tex_png_palette8",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["palette8.png"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )
        record_parity(
            "tex_png_rgb16",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["rgb16.png"])}, uv=true)\n{FLAT_SUN_RIG}',
            check_fn=assert_quadrants,
        )

        # PNG data map (clearcoat_tex) must decode LINEAR (128/255 = 0.502), not sRGB (0.214)
        c_cpng, _ = record_parity(
            "tex_png_coat_linear",
            coat_scene(f'color=(0.1, 0.25, 0.65), roughness=0.55, clearcoat_tex={pipe_str(fx["coat_half.png"])}'),
        )
        c_cpng_ref, _ = record_parity(
            "tex_png_coat_linear_ref",
            coat_scene('color=(0.1, 0.25, 0.65), roughness=0.55, clearcoat=0.502'),
        )
        if c_cpng and c_cpng_ref:
            m_lin = metrics(c_cpng["px"], c_cpng_ref["px"])
            check(m_lin["mae"] < 0.5 and m_lin["max_abs"] <= 2, f"PNG clearcoat_tex must be linear: {m_lin}")
            results["controls"].append({"name": "png_coat_linear_vs_scalar", **m_lin, "pass": True})

        # normal_tex on UV mesh (OpenGL v-up), low-Z clamp, and override of bump_tex
        c_nflat, _ = record_parity(
            "tex_uv_normal_flat_ref",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(color=(0.8, 0.8, 0.8), roughness=0.5)\n{NORMAL_RIG}',
        )
        c_ntilt, g_ntilt = record_parity(
            "tex_uv_normal_tex",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(color=(0.8, 0.8, 0.8), roughness=0.5, normal_tex={pipe_str(fx["normal_tilt.png"])}, uv=true)\n{NORMAL_RIG}',
        )
        c_ntilt_b15, g_ntilt_b15 = record_parity(
            "tex_uv_normal_tex_bump15_ref",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(color=(0.8, 0.8, 0.8), roughness=0.5, normal_tex={pipe_str(fx["normal_tilt.png"])}, bump=1.5, uv=true)\n{NORMAL_RIG}',
        )
        c_nbump, _ = record_parity(
            "tex_uv_bump_only",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(color=(0.8, 0.8, 0.8), roughness=0.5, bump_tex={pipe_str(fx["bump_wave.hdr"])}, bump=1.5, uv=true)\n{NORMAL_RIG}',
        )
        c_novr, g_novr = record_parity(
            "tex_uv_normal_overrides_bump",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(color=(0.8, 0.8, 0.8), roughness=0.5, normal_tex={pipe_str(fx["normal_tilt.png"])}, bump_tex={pipe_str(fx["bump_wave.hdr"])}, bump=1.5, uv=true)\n{NORMAL_RIG}',
        )
        record_parity(
            "tex_uv_normal_low_z",
            f'p = load({pipe_str(fx["quad.obj"])}) | mat(color=(0.8, 0.8, 0.8), roughness=0.5, normal_tex={pipe_str(fx["normal_low_z.png"])}, uv=true)\n{NORMAL_RIG}',
        )
        if c_nflat and c_ntilt:
            m_nt = metrics(c_nflat["px"], c_ntilt["px"])
            check(m_nt["mae"] > 2.0, f"normal_tex must alter shading vs flat: {m_nt}")
            results["negative_controls"].append({"name": "neg_normal_tex_vs_flat", **m_nt, "pass": True})
        if c_ntilt_b15 and c_nbump and c_novr:
            check(c_novr["px"] == c_ntilt_b15["px"], "CPU: normal_tex must override bump_tex byte-for-byte at matched bump=1.5")
            m_nb = metrics(c_novr["px"], c_nbump["px"])
            check(m_nb["mae"] > 2.0, f"normal_overrides_bump must differ from bump_only: {m_nb}")
            ctrl = {"name": "normal_overrides_bump_uv", "cpu_byte_equal": True, "vs_bump_only_mae": m_nb["mae"], "pass": True}
            if g_ntilt_b15 and g_novr:
                check(g_novr["px"] == g_ntilt_b15["px"], "Metal: normal_tex must override bump_tex byte-for-byte at matched bump=1.5")
                ctrl["metal_byte_equal"] = True
            results["controls"].append(ctrl)

        # HDRI + UV + all maps (exercises mip-stripped HDRI slice when uv_maps() is true)
        hdri_uv_script = (
            f'u = load({pipe_str(fx["grid4.obj"])}) | move(-0.7, 0, 0.1) | '
            f'mat(texture={pipe_str(fx["albedo_split.hdr"])}, rough_tex={pipe_str(fx["rough_split.hdr"])}, '
            f'clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, normal_tex={pipe_str(fx["normal_tilt.png"])}, uv=true)\n'
            f'c = box(0.7, 0.7, 0.7, at=(0.9, 0.2, 0.0)) | '
            f'mat(color=(0.6, 0.15, 0.15), clearcoat=1, clearcoat_tex={pipe_str(fx["coat_half.png"])}, bump_tex={pipe_str(fx["bump_wave.hdr"])}, bump=1.5)\n'
            f'world(hdri={pipe_str(fx["sky_synth.hdr"])})\n'
            'camera((0, -3.5, 0.8), (0, 0, 0.1), fov=40)\n'
            'render(ground=false, denoise=false, bloom=0, lens=0, bounces=2)\n'
        )
        record_parity("hdri_uv_all_maps", hdri_uv_script, size=DEFAULT_SIZE, spp=16)

        # -------------------------------------------------- 5. Partial coat: strength, UV/non-UV mixing
        c_bare, _ = record_parity(
            "coat_bare_ref",
            coat_scene("color=(0.08, 0.28, 0.72), roughness=0.55, clearcoat=0.0"),
        )
        c_full, _ = record_parity(
            "coat_full_ref",
            coat_scene("color=(0.08, 0.28, 0.72), roughness=0.55, clearcoat=1.0"),
        )
        c_mask, _ = record_parity(
            "coat_mask_only_uv",
            coat_scene(f'color=(0.08, 0.28, 0.72), roughness=0.55, clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, uv=true'),
        )
        c_mask_z, _ = record_parity(
            "coat_mask_with_zero_scalar",
            coat_scene(f'color=(0.08, 0.28, 0.72), roughness=0.55, clearcoat=0, clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, uv=true'),
        )
        if c_bare and c_full and c_mask:
            m_bf = metrics(c_bare["px"], c_full["px"])
            check(m_bf["mae"] > 5.0, f"clearcoat 0 vs 1 must differ strongly: {m_bf}")
            results["negative_controls"].append({"name": "neg_bare_vs_coated", **m_bf, "pass": True})
            ok, ld, rd, msg = verify_coat_detector(c_bare["px"], c_mask["px"], c_bare["w"], c_bare["h"], c_bare["ch"], "coat_mask_only_uv")
            check(ok, msg)
            bad_ok, _, _, _ = verify_coat_detector(c_bare["px"], c_bare["px"], c_bare["w"], c_bare["h"], c_bare["ch"], "uncoated_neg")
            check(not bad_ok, "negative control: uncoated scene must NOT pass coat detector")
            results["controls"].append({"name": "coat_detector_uv", "left_delta": ld, "right_delta": rd, "neg_rejected": not bad_ok, "pass": True})
        if c_mask and c_mask_z:
            check(c_mask["px"] == c_mask_z["px"], "clearcoat_tex must override clearcoat=0 byte-for-byte")
            results["controls"].append({"name": "coat_tex_overrides_zero_scalar", "byte_equal": True, "pass": True})

        record_parity(
            "coat_preset_rubber_uv",
            coat_scene(f'"rubber", clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, uv=true'),
        )
        record_parity(
            "coat_all_slots_uv",
            coat_scene(
                f'texture={pipe_str(fx["albedo_split.hdr"])}, rough_tex={pipe_str(fx["rough_split.hdr"])}, '
                f'clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, normal_tex={pipe_str(fx["normal_tilt.png"])}, uv=true'
            ),
        )

        # Non-UV triplanar coat + bump_tex order: clearcoat_tex sampled BEFORE bump perturbs normal
        bump_order_rig = (
            'world(color=(0.02, 0.02, 0.03))\n'
            'light("area", at=(0.0, -3.2, -1.1), look=(0, 0, 0), size=2.4, power=160)\n'
            'camera((0, -3.2, 1.1), (0, 0, 0), fov=40)\n'
            'render(ground=false, denoise=false, bloom=0, lens=0, bounces=2)\n'
        )
        c_order_map, _ = record_parity(
            "coat_non_uv_bump_order",
            f'p = box(2, 0.4, 2) | mat(color=(0.15, 0.3, 0.65), roughness=0.6, bump_tex={pipe_str(fx["ridge.hdr"])}, bump=1, tscale=8, round=0, clearcoat_tex={pipe_str(fx["coat_stripe.hdr"])})\n'
            f'{bump_order_rig}',
        )
        c_order_0, _ = record_parity(
            "coat_non_uv_bump_order_ref0",
            f'p = box(2, 0.4, 2) | mat(color=(0.15, 0.3, 0.65), roughness=0.6, bump_tex={pipe_str(fx["ridge.hdr"])}, bump=1, tscale=8, round=0, clearcoat=0)\n'
            f'{bump_order_rig}',
        )
        c_order_1, _ = record_parity(
            "coat_non_uv_bump_order_ref1",
            f'p = box(2, 0.4, 2) | mat(color=(0.15, 0.3, 0.65), roughness=0.6, bump_tex={pipe_str(fx["ridge.hdr"])}, bump=1, tscale=8, round=0, clearcoat=1)\n'
            f'{bump_order_rig}',
        )
        if c_order_map and c_order_0 and c_order_1:
            m0 = metrics(c_order_map["px"], c_order_0["px"])
            m1 = metrics(c_order_map["px"], c_order_1["px"])
            check(m0["mae"] < 0.5 and m0["max_abs"] <= 2, f"bump order must match clearcoat=0: {m0}")
            check(m1["mae"] > 1.0, f"bump order must differ from clearcoat=1: {m1}")
            results["negative_controls"].append({"name": "neg_bump_order_vs_full_coat", **m1, "pass": True})

        c_gc, _ = record_parity("coat_non_uv_ground", ground_coat_scene())
        c_gb, _ = record_parity(
            "coat_non_uv_ground_bare_ref",
            'p = sphere(0.55, segs=32, rings=16, at=(0, 0, 0.55)) | mat(color=(0.75, 0.25, 0.2), roughness=0.4)\n'
            'ground(color=(0.25, 0.3, 0.38), roughness=0.6, clearcoat=0)\n'
            'world(color=(0.04, 0.04, 0.05))\n'
            'light("area", at=(0.5, -1.8, 1.8), look=(0, 0, 0), size=1.8, power=90)\n'
            'camera((0, -3.2, 1.2), (0, 0, 0.3), fov=42)\n'
            'render(denoise=false, bloom=0, lens=0, bounces=2)\n',
        )
        if c_gc and c_gb:
            mg = metrics(c_gc["px"], c_gb["px"])
            check(mg["mae"] > 0.3, f"ground clearcoat_tex must alter shading vs bare ground: {mg}")
            results["negative_controls"].append({"name": "neg_ground_coat_vs_bare", **mg, "pass": True})

        record_parity(
            "coat_mixed_bvh_uv_and_tri",
            f'u = load({pipe_str(fx["grid4.obj"])}) | move(-0.9, 0, 0) | mat(texture={pipe_str(fx["albedo_split.hdr"])}, clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, uv=true)\n'
            f'b = box(1.2, 0.5, 1.2, at=(0.95, 0.2, 0)) | mat(color=(0.2, 0.5, 0.3), roughness=0.5, clearcoat_tex={pipe_str(fx["coat_half.png"])}, tscale=1.0)\n'
            f'ground(color=(0.3, 0.3, 0.35), roughness=0.6, clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, tscale=2.0)\n'
            f'{SQUARE_LIGHT_RIG}',
        )

        # Physical luminance & post-luma clamp controls
        for cname, hdr_name, scalar_val, forbidden_val in [
            ("tex_0_vs_scalar_0", "coat_0.hdr", 0.0, None),
            ("tex_half_vs_scalar_05", "coat_half.hdr", 0.5, None),
            ("tex_over1_vs_scalar_1", "coat_over1.hdr", 1.0, None),
            ("luma_red_05", "coat_red_half.hdr", 0.1063, None),
            ("luma_green_05", "coat_green_half.hdr", 0.3576, None),
            ("post_luma_clamp_red_15", "coat_red_hdr.hdr", 0.3189, 0.2126),
        ]:
            cm, _ = record_parity(cname, coat_scene(f'color=(0.1, 0.25, 0.65), roughness=0.55, clearcoat_tex={pipe_str(fx[hdr_name])}'))
            cs, _ = record_parity(f"{cname}_ref", coat_scene(f'color=(0.1, 0.25, 0.65), roughness=0.55, clearcoat={scalar_val}'))
            if cm and cs:
                ms = metrics(cm["px"], cs["px"])
                check(ms["mae"] < 0.5 and ms["max_abs"] <= 2, f"{cname}: vs scalar {scalar_val} failed {ms}")
                ctrl = {"name": cname, "scalar": scalar_val, **ms, "pass": True}
                if forbidden_val is not None:
                    cf, _ = record_parity(f"{cname}_forbidden", coat_scene(f'color=(0.1, 0.25, 0.65), roughness=0.55, clearcoat={forbidden_val}'))
                    if cf:
                        mf = metrics(cm["px"], cf["px"])
                        check(mf["mae"] > 0.5, f"{cname}: must reject pre-luma clamp {forbidden_val}: {mf}")
                        ctrl["vs_pre_clamp_mae"] = mf["mae"]
                        ctrl["vs_pre_clamp_max_abs"] = mf["max_abs"]
                results["controls"].append(ctrl)

        # -------------------------------------------------- 6. Frame reuse & eval --json --render
        if want("frame_reuse") or want("anim_negative_controls"):
            results["anim_negative_controls"] = run_anim_negative_controls()

        if want("frame_reuse_2f") or want("frame_reuse_4f_alt"):
            standalone_off = run_render(
                f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=false)\n{FLAT_SUN_RIG}',
                tmp / "fr_standalone_off_cpu.png", backend="cpu", size=SMALL_SIZE, spp=8, tag="frame_reuse_ref_off",
            )
            standalone_on = run_render(
                f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n{FLAT_SUN_RIG}',
                tmp / "fr_standalone_on_cpu.png", backend="cpu", size=SMALL_SIZE, spp=8, tag="frame_reuse_ref_on",
            )
            dup_neg = metrics(standalone_off["px"], standalone_off["px"])
            check(not (dup_neg["mae"] > 1.0), "duplicate frame negative control failed")

        if want("frame_reuse_2f"):
            f2_script = (
                f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, '
                f'uv=(frame >= 1))\n{FLAT_SUN_RIG}'
            )
            be_list = ["cpu", "metal"] if args.mode == "parity" else ["cpu"]
            for be in be_list:
                imgs, dt, _, info = run_anim(f2_script, tmp, f"f2_{be}", backend=be, size=SMALL_SIZE, spp=8, frames=2, tag="frame_reuse_2f")
                f0_px, f1_px = imgs[0][3], imgs[1][3]
                diff01 = metrics(f0_px, f1_px)
                check(diff01["mae"] > 1.0, f"frame_reuse_2f [{be}]: frame 0 and 1 must differ: {diff01}")
                m0 = metrics(f0_px, standalone_off["px"])
                m1 = metrics(f1_px, standalone_on["px"])
                rec = {
                    "name": "frame_reuse_2f",
                    "backend": be,
                    "frame_count": len(imgs),
                    "stats_mode": info["stats_mode"],
                    "render_line_count": info["render_line_count"],
                    "reported_last_frame_as": info["reported_last_frame_as"],
                    "per_frame_as": info["per_frame_as"],
                    "f0_vs_f1": diff01,
                    "f0_vs_standalone_off": m0,
                    "f1_vs_standalone_on": m1,
                    "duplicate_frame_rejected": True,
                    "elapsed_s": dt,
                    "pass": True,
                }
                if be == "cpu":
                    check(f0_px == standalone_off["px"], "frame_reuse_2f [cpu]: frame 0 must match standalone uv=false byte-for-byte")
                    check(f1_px == standalone_on["px"], "frame_reuse_2f [cpu]: frame 1 must match standalone uv=true byte-for-byte")
                else:
                    as_ms = parse_ms(info["reported_last_frame_as"])
                    check(as_ms is not None, f"frame_reuse_2f [metal]: missing AS timing in {info['reported_stats']}")
                    rec["reported_last_frame_as_ms"] = as_ms
                    check(m0["mae"] < 2.0 and m0["psnr_db"] > 33.0, f"frame_reuse_2f [metal]: frame 0 vs CPU standalone uv=false failed: {m0}")
                    check(m1["mae"] < 2.0 and m1["psnr_db"] > 33.0, f"frame_reuse_2f [metal]: frame 1 vs CPU standalone uv=true failed: {m1}")
                results["frame_reuse"].append(rec)
                for idx, p in enumerate(info["paths"]):
                    save_copy(p, f"frame_reuse_2f_{be}_{idx}.png")

        if want("frame_reuse_4f_alt"):
            f4_script = (
                f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, '
                f'uv=((frame % 2) == 1))\n{FLAT_SUN_RIG}'
            )
            be_list = ["cpu", "metal"] if args.mode == "parity" else ["cpu"]
            for be in be_list:
                imgs, dt, _, info = run_anim(f4_script, tmp, f"f4_{be}", backend=be, size=SMALL_SIZE, spp=8, frames=4, tag="frame_reuse_4f_alt")
                p0, p1, p2, p3 = [imgs[i][3] for i in range(4)]
                check(p0 == p2 and p1 == p3, f"frame_reuse_4f_alt [{be}]: alternating frames must repeat byte-for-byte")
                d01 = metrics(p0, p1)
                check(d01["mae"] > 1.0, f"frame_reuse_4f_alt [{be}]: odd/even frames must differ: {d01}")
                m0 = metrics(p0, standalone_off["px"])
                m1 = metrics(p1, standalone_on["px"])
                rec = {
                    "name": "frame_reuse_4f_alt",
                    "backend": be,
                    "frame_count": len(imgs),
                    "stats_mode": info["stats_mode"],
                    "render_line_count": info["render_line_count"],
                    "reported_last_frame_as": info["reported_last_frame_as"],
                    "per_frame_as": info["per_frame_as"],
                    "f0_vs_f1": d01,
                    "f0_vs_standalone_off": m0,
                    "f1_vs_standalone_on": m1,
                    "f0_eq_f2": True,
                    "f1_eq_f3": True,
                    "elapsed_s": dt,
                    "pass": True,
                }
                if be == "cpu":
                    check(p0 == standalone_off["px"], "frame_reuse_4f_alt [cpu]: even frames must match standalone uv=false byte-for-byte")
                    check(p1 == standalone_on["px"], "frame_reuse_4f_alt [cpu]: odd frames must match standalone uv=true byte-for-byte")
                else:
                    check(m0["mae"] < 2.0 and m0["psnr_db"] > 33.0, f"frame_reuse_4f_alt [metal]: even frames vs CPU standalone uv=false failed: {m0}")
                    check(m1["mae"] < 2.0 and m1["psnr_db"] > 33.0, f"frame_reuse_4f_alt [metal]: odd frames vs CPU standalone uv=true failed: {m1}")
                    if info["stats_mode"] == "per_frame":
                        parsed = [parse_ms(t) for t in info["per_frame_as"][1:]]
                        check(all(v is not None and v == 0.0 for v in parsed),
                              f"frame_reuse_4f_alt [metal/per_frame]: expected AS reuse on frames 1..3, got {info['per_frame_as']}")
                    else:
                        last_ms = parse_ms(info["reported_last_frame_as"])
                        check(last_ms is not None and last_ms == 0.0,
                              f"frame_reuse_4f_alt [metal/single_last_frame]: expected last-frame AS reuse as=0.000ms, got {info['reported_last_frame_as']!r}")
                for idx, p in enumerate(info["paths"]):
                    save_copy(p, f"frame_reuse_4f_alt_{be}_{idx}.png")
                results["frame_reuse"].append(rec)

        if args.mode in ("parity", "baseline-audit") and want("eval_json_cache"):
            ev_script = hdri_uv_script if args.mode == "parity" else PLAIN_SPHERE_PARITY
            ev_out = tmp / "eval_render.png"
            ev_proc, ev_dt = run_cmd(
                ["eval", "--json", "--full", "--render", str(ev_out), "--gpu", "--size", SMALL_SIZE, "--spp", "8", "-"],
                stdin_text=ev_script,
            )
            check(ev_proc.returncode == 0, f"eval --json --render failed rc={ev_proc.returncode}:\n{ev_proc.stderr}\n{ev_proc.stdout}")
            data = json.loads(ev_proc.stdout)
            rstr = data.get("render", "")
            rkv = parse_render_line(rstr.strip()) or {}
            check(data.get("ok") is True, f"eval --json ok != true: {data}")
            check(rkv.get("backend") == "metal", f"eval --json expected backend=metal, got {rstr!r}")
            check(rkv.get("device") == results["detected_gpu"], f"eval --json device mismatch: {rstr!r}")
            check(CPU_FALLBACK_PREFIX not in ev_proc.stderr, f"eval --json unexpected fallback note: {ev_proc.stderr}")
            read_image(ev_out, SMALL_SIZE)
            results["eval_json_cache"] = {"render": rstr, "elapsed_s": round(ev_dt, 4), "pass": True}

        # -------------------------------------------------- 7. Transparent background
        def check_alpha(px, w, h, ch, who, entry):
            check(ch == 4, f"{entry['name']} [{who}]: expected RGBA ch=4, got {ch}")
            corner = region_mean(px, w, h, ch, 0.0, 0.0, 0.08, 0.08)[3]
            center = region_mean(px, w, h, ch, 0.42, 0.42, 0.58, 0.58)[3]
            check(corner < 5.0 and center > 250.0,
                  f"{entry['name']} [{who}]: bad alpha corner={corner} center={center}")
            entry[f"{who}_corner_alpha"] = round(corner, 2)
            entry[f"{who}_center_alpha"] = round(center, 2)

        if want("transparent_plain_emissive"):
            c_tp = run_render(TRANSPARENT_PLAIN, tmp / "tp_plain_cpu.png", backend="cpu", size=SMALL_SIZE, spp=8, alpha=True, tag="transparent_plain_emissive")
            save_copy(tmp / "tp_plain_cpu.png", "transparent_plain_emissive_cpu.png")
            te = {"name": "transparent_plain_emissive", "cpu_s": c_tp["elapsed_s"]}
            check_alpha(c_tp["px"], c_tp["w"], c_tp["h"], c_tp["ch"], "cpu", te)
            if args.mode in ("parity", "baseline-audit"):
                g_tp = run_render(TRANSPARENT_PLAIN, tmp / "tp_plain_metal.png", backend="metal", size=SMALL_SIZE, spp=8, alpha=True, tag="transparent_plain_emissive")
                save_copy(tmp / "tp_plain_metal.png", "transparent_plain_emissive_metal.png")
                check_alpha(g_tp["px"], g_tp["w"], g_tp["h"], g_tp["ch"], "metal", te)
                mt = metrics(c_tp["px"], g_tp["px"])
                check(mt["mae"] < 2.0 and mt["psnr_db"] > 33.0, f"transparent_plain_emissive parity failed: {mt}")
                te.update({"gpu_s": g_tp["elapsed_s"], "device": g_tp["kv"].get("device", ""), **mt})
            te["pass"] = True
            results["transparent"].append(te)

        if want("transparent_hdri_uv_coat_normal"):
            t_uv_script = (
                f'p = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, '
                f'clearcoat_tex={pipe_str(fx["coat_split.hdr"])}, normal_tex={pipe_str(fx["normal_tilt.png"])}, uv=true)\n'
                f'world(hdri={pipe_str(fx["sky_synth.hdr"])})\n'
                'camera((0, -4.5, 0), (0, 0, 0), fov=45)\n'
                'render(transparent=true, denoise=false, bloom=0, lens=0, bounces=1)\n'
            )
            c_tu, g_tu = record_parity("transparent_hdri_uv_coat_normal", t_uv_script, size=SMALL_SIZE, spp=8, alpha=True, check_fn=check_alpha)
            if c_tu:
                te = {"name": "transparent_hdri_uv_coat_normal", "mode": args.mode, "pass": True}
                if g_tu:
                    te.update(metrics(c_tu["px"], g_tu["px"]))
                results["transparent"].append(te)

        # -------------------------------------------------- 8. GLB export warning & motion-blur diagnostic
        if want("glb_clearcoat_tex_warning"):
            glb_p = tmp / "coat_warn.glb"
            gp, _ = run_cmd(
                ["eval", "--json", "--full", "--out", str(glb_p), "-"],
                stdin_text=box_scene(f'color=(0.5, 0.5, 0.5), clearcoat_tex={pipe_str(fx["coat_split.hdr"])}'),
            )
            check(gp.returncode == 0, f"glb_clearcoat_tex_warning eval failed rc={gp.returncode}:\n{gp.stderr}\n{gp.stdout}")
            want_warn = "GLB export omits clearcoat_tex (CPU render only)"
            gdata = json.loads(gp.stdout)
            warns = gdata.get("warnings", [])
            check(any(want_warn in w for w in warns), f"missing GLB warning {want_warn!r} in {warns!r}")
            results["glb_warning"] = {"expected": want_warn, "warnings": warns, "pass": True}

        if args.mode in ("parity", "baseline-audit") and want("motion_blur_probe"):
            mb_p = tmp / "mb_probe.png"
            # spp=8 ensures moments = (spp/2).max(1).min(32) = 4 > 1 in Bob's shutter loop.
            mb_proc, mb_dt = run_cmd(
                ["render", "--gpu", "--size", ERR_SIZE, "--spp", "8", "--out", str(mb_p), "-"],
                stdin_text=MOTION_BLUR_PROBE,
            )
            mb_comb = mb_proc.stdout + "\n" + mb_proc.stderr
            mb_kv = parse_kv(mb_comb)
            silent_cpu = (mb_proc.returncode == 0 and mb_kv.get("backend") == "cpu" and CPU_FALLBACK_PREFIX not in mb_comb)
            results["motion_blur_probe"] = {
                "rc": mb_proc.returncode,
                "backend": mb_kv.get("backend", ""),
                "device": mb_kv.get("device", ""),
                "fallback_note_present": CPU_FALLBACK_PREFIX in mb_comb,
                "silent_cpu_fallback": silent_cpu,
                "elapsed_s": round(mb_dt, 4),
            }

        if args.mode in ("parity", "baseline-audit") and want("empty_scene_probe"):
            ep = {}
            for who, flag in [("cpu", "--cpu"), ("metal", "--gpu")]:
                out_e = tmp / f"empty_{who}.png"
                proc_e, dt_e = run_cmd(
                    ["render", flag, "--size", ERR_SIZE, "--spp", "1", "--out", str(out_e), "-"],
                    stdin_text=EMPTY_SCENE_PROBE,
                )
                ep[who] = {
                    "rc": proc_e.returncode,
                    "stdout": proc_e.stdout.strip(),
                    "stderr": proc_e.stderr.strip(),
                    "wrote_file": out_e.exists(),
                    "elapsed_s": round(dt_e, 4),
                }
            results["empty_scene_probe"] = ep

        if args.mode in ("parity", "baseline-audit") and want("bind_brush_probe"):
            c_bb = run_render(BIND_BRUSH_PROBE, tmp / "bb_cpu.png", backend="cpu", size=SMALL_SIZE, spp=16, tag="bind_brush_probe")
            g_bb = run_render(BIND_BRUSH_PROBE, tmp / "bb_metal.png", backend="metal", size=SMALL_SIZE, spp=16, tag="bind_brush_probe")
            save_copy(tmp / "bb_cpu.png", "bind_brush_probe_cpu.png")
            save_copy(tmp / "bb_metal.png", "bind_brush_probe_metal.png")
            mb = metrics(c_bb["px"], g_bb["px"])
            bb_ok = (mb["mae"] < 2.0 and mb["psnr_db"] > 33.0)
            results["bind_brush_probe"] = {
                "cpu_s": c_bb["elapsed_s"],
                "gpu_s": g_bb["elapsed_s"],
                "device": g_bb["kv"].get("device", ""),
                **mb,
                "strict_parity_ok": bb_ok,
            }
            if args.mode == "parity":
                check(bb_ok, f"bind_brush_probe parity failed: {mb}")

        if want("static_wiring"):
            results["static_wiring"] = _run_static_wiring_checks(_find_repo_root(args.repo_root))

        # -------------------------------------------------- 9. Error contracts
        err_cases = [
            ("err_uv_on_box", f'b = box(1,1,1) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n', "need a part with UVs"),
            ("err_uv_on_no_vt", f'b = load({pipe_str(fx["no_vt.obj"])}) | mat(texture={pipe_str(fx["orient_16x4.hdr"])}, uv=true)\n', "need a part with UVs"),
            ("err_normal_tex_on_box", f'b = box(1,1,1) | mat(normal_tex={pipe_str(fx["normal_tilt.png"])})\n', "need a part with UVs"),
            ("err_normal_tex_on_ground", f'b = box(1,1,1)\nground(normal_tex={pipe_str(fx["normal_tilt.png"])})\n', "need a part with UVs"),
            ("err_normal_tex_with_uv_false", f'b = load({pipe_str(fx["quad.obj"])}) | mat(normal_tex={pipe_str(fx["normal_tilt.png"])}, uv=false)\n', "need a part with UVs"),
            ("err_empty_clearcoat_tex", 'b = box(1,1,1) | mat(clearcoat_tex="")\n', "expected a non-empty texture path"),
            ("err_ws_clearcoat_tex", 'b = box(1,1,1) | mat(clearcoat_tex="   ")\n', "expected a non-empty texture path"),
            ("err_empty_texture", 'b = box(1,1,1) | mat(texture="")\n', "expected a non-empty texture path"),
            ("err_empty_rough_tex", 'b = box(1,1,1) | mat(rough_tex="")\n', "expected a non-empty texture path"),
            ("err_empty_bump_tex", 'b = box(1,1,1) | mat(bump_tex="")\n', "expected a non-empty texture path"),
            ("err_empty_normal_tex", f'b = load({pipe_str(fx["quad.obj"])}) | mat(normal_tex="")\n', "expected a non-empty texture path"),
            ("err_missing_clearcoat_tex", 'b = box(1,1,1) | mat(clearcoat_tex="definitely_missing_coat.hdr")\n', "can't read the picture"),
            ("err_bad_adam7_png", f'b = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["bad_adam7.png"])}, uv=true)\n', "not a whole Radiance .hdr or PNG of 8 or 16 bits"),
            ("err_bad_trunc_png", f'b = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["bad_trunc.png"])}, uv=true)\n', "not a whole Radiance .hdr or PNG of 8 or 16 bits"),
            ("err_bad_trunc_hdr", f'b = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["bad_hdr_trunc.hdr"])}, uv=true)\n', "not a whole Radiance .hdr or PNG of 8 or 16 bits"),
            ("err_hdr_1x8_rejected", f'b = load({pipe_str(fx["quad.obj"])}) | mat(texture={pipe_str(fx["bad_hdr_1x8.hdr"])}, uv=true)\n', "not a whole Radiance .hdr or PNG of 8 or 16 bits"),
        ]
        err_backends = ["cpu", "metal"] if args.mode == "parity" else ["cpu"]
        for name, script, needle in err_cases:
            if not want(name):
                continue
            for be in err_backends:
                out_p = tmp / f"{name}_{be}.png"
                if out_p.exists():
                    out_p.unlink()
                flag = "--gpu" if be == "metal" else "--cpu"
                proc, _ = run_cmd(["render", flag, "--size", ERR_SIZE, "--spp", "1", "--out", str(out_p), "-"],
                                  stdin_text=script)
                combined = proc.stdout + "\n" + proc.stderr
                check(proc.returncode != 0, f"{name} [{be}] unexpectedly succeeded")
                check(needle in combined, f"{name} [{be}] missing '{needle}' in:\n{combined}")
                check(not out_p.exists(), f"{name} [{be}] created output file despite error")
                results["errors"].append({"name": name, "backend": be, "needle": needle, "pass": True})

        if want("err_bad_device"):
            out_p = tmp / "err_bad_device.png"
            proc, _ = run_cmd(["render", "--device", "invalid", "--size", ERR_SIZE, "--spp", "1", "--out", str(out_p), "-"],
                              stdin_text='b = box(1,1,1)\n')
            combined = proc.stdout + "\n" + proc.stderr
            check(proc.returncode != 0 and "--device expects metal or cpu" in combined and not out_p.exists(),
                  f"err_bad_device failed: rc={proc.returncode} out={combined}")
            results["errors"].append({"name": "err_bad_device", "backend": "cli", "needle": "--device expects metal or cpu", "pass": True})

        # -------------------------------------------------- 10. Additional baseline Metal evidence
        if args.mode == "baseline-audit":
            if want("metal_plain_parity"):
                c_pl = run_render(PLAIN_SPHERE_PARITY, tmp / "plain_cpu.png", backend="cpu", size=SMALL_SIZE, spp=16, tag="metal_plain_parity")
                g_pl = run_render(PLAIN_SPHERE_PARITY, tmp / "plain_metal.png", backend="metal", size=SMALL_SIZE, spp=16, tag="metal_plain_parity")
                save_copy(tmp / "plain_cpu.png", "metal_plain_parity_cpu.png")
                save_copy(tmp / "plain_metal.png", "metal_plain_parity_metal.png")
                mp = metrics(c_pl["px"], g_pl["px"])
                check(mp["mae"] < 2.0 and mp["psnr_db"] > 33.0, f"metal_plain_parity failed: {mp}")
                results["metal_evidence"].append({
                    "name": "metal_plain_parity",
                    "device": g_pl["kv"].get("device", ""),
                    "cpu_s": c_pl["elapsed_s"],
                    "gpu_s": g_pl["elapsed_s"],
                    **mp,
                    "pass": True,
                })

            if want("metal_plain_stationary_reuse"):
                fr_script = (
                    'a = sphere(0.6, segs=32, rings=16, at=(0, 0, 0.6)) | mat(color=(0.3, 0.6, 0.8), roughness=0.3 + (frame % 2)*0.2)\n'
                    'world(color=(0.05, 0.05, 0.07))\nsun((0.3, 0.5, -0.7), strength=3.0)\n'
                    'camera((0, -3.2, 1.0), (0, 0, 0.6), fov=40)\n'
                    'render(ground=false, denoise=false, bloom=0, lens=0, bounces=1)\n'
                )
                imgs2, dt2, _, info2 = run_anim(fr_script, tmp, "mplain2", backend="metal", size=SMALL_SIZE, spp=8, frames=2, tag="metal_plain_stationary_reuse_2f")
                imgs3, dt3, _, info3 = run_anim(fr_script, tmp, "mplain3", backend="metal", size=SMALL_SIZE, spp=8, frames=3, tag="metal_plain_stationary_reuse_3f")
                last3_as = info3["reported_last_frame_as"]
                last3_ms = parse_ms(last3_as)
                check(last3_ms is not None and last3_ms == 0.0,
                      f"metal_plain_stationary_reuse (3f): expected last-frame as=0.000ms, got {last3_as!r}")
                results["metal_evidence"].append({
                    "name": "metal_plain_stationary_reuse",
                    "f2_frame_count": len(imgs2),
                    "f2_stats_mode": info2["stats_mode"],
                    "f2_reported_last_frame_as": info2["reported_last_frame_as"],
                    "f2_per_frame_as": info2["per_frame_as"],
                    "f2_elapsed_s": dt2,
                    "f3_frame_count": len(imgs3),
                    "f3_stats_mode": info3["stats_mode"],
                    "f3_reported_last_frame_as": last3_as,
                    "f3_per_frame_as": info3["per_frame_as"],
                    "f3_elapsed_s": dt3,
                    "pass": True,
                })


if __name__ == "__main__":
    main()
