#!/usr/bin/env python3
"""Cylindrical image displacement: watertight, exact interiors, seam, mask, midlevel."""
import json, math, os, struct, subprocess, sys, tempfile, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BOB = os.environ.get("BOB", os.path.join(ROOT, "bazel-bin", "bob"))
if not os.path.isfile(BOB):
    BOB = os.path.join(ROOT, "dist", "bob-linux-x86_64")


def write_pgm(path, w, h, pix):
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        f.write(bytes(pix))


def write_png(path, w, h, pix):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(pix[y * w : (y + 1) * w]) for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def eval_json(src, cwd):
    p = subprocess.run([BOB, "eval", "--json", "--full", "-"], input=src, text=True, capture_output=True, cwd=cwd)
    if p.returncode != 0:
        raise SystemExit(f"bob failed: {p.stderr or p.stdout}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def eval_obj(src, cwd, out):
    p = subprocess.run([BOB, "eval", "--out", out, "-"], input=src, text=True, capture_output=True, cwd=cwd)
    if p.returncode != 0:
        raise SystemExit(f"bob obj failed: {p.stderr or p.stdout}")
    verts = []
    with open(out) as f:
        for line in f:
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                verts.append((float(x), float(y), float(z)))
    return verts


def radii(verts, rmin, rmax):
    out = []
    for x, y, z in verts:
        r = math.hypot(x, y)
        if rmin <= r <= rmax:
            out.append((r, z, math.atan2(y, x)))
    return out


def fail(msg):
    print("FAIL", msg)
    return 1


def main():
    if not os.path.isfile(BOB) or not os.access(BOB, os.X_OK):
        print("SKIP: no bob binary at", BOB)
        return 0
    # Release binaries through 1.0.2 have no displace_cyl; skip rather than fail the suite.
    probe = subprocess.run([BOB, "eval", "-"], input='p = cyl(1,1) | displace_cyl("x.pgm")\n', text=True, capture_output=True)
    if probe.returncode != 0 and "unknown function" in (probe.stderr + probe.stdout):
        print("SKIP: this bob binary has no displace_cyl")
        return 0

    nfail = 0
    with tempfile.TemporaryDirectory() as d:
        pgm = os.path.join(d, "relief.pgm")
        png = os.path.join(d, "relief.png")
        w = h = 16
        pix = []
        for y in range(h):
            for x in range(w):
                pix.append(255 if 4 <= x <= 6 else (0 if 11 <= x <= 13 else 128))
        write_pgm(pgm, w, h, pix)
        write_png(png, w, h, pix)

        ro, ri, hh = 0.02, 0.012, 0.04
        base = f'p = pipe({ro}, {ri}, {hh}, segs=48, z0=0)\n'
        src = base + f'p = p | displace_cyl("{pgm}", strength=0.0015, midlevel=0.5, z=(0.008, 0.032), r_min=0.016, feather=0.002, subdivs=2)\n'
        info = eval_json(src, d)
        part = next(iter(info["parts"].values()))
        if not part.get("watertight") or part.get("boundary_edges", 0) or part.get("non_manifold_edges", 0):
            nfail += fail(f"not watertight: {part}")
        else:
            print("ok  watertight")

        obj = os.path.join(d, "out.obj")
        verts = eval_obj(src, d, obj)
        inner = [math.hypot(x, y) for x, y, z in verts if math.hypot(x, y) < 0.015]
        if not inner or max(abs(r - ri) for r in inner) > 2e-5:
            nfail += fail(f"inner bore moved: {None if not inner else (min(inner), max(inner))}")
        else:
            print("ok  inner bore exact")

        zs = [z for _, _, z in verts]
        if abs(min(zs) - 0.0) > 2e-5 or abs(max(zs) - hh) > 2e-5:
            nfail += fail(f"rim z changed: {min(zs)} .. {max(zs)}")
        else:
            print("ok  top/bottom z exact")

        # Unmasked outer wall (near z=0 rim) stays at ro.
        rim = [math.hypot(x, y) for x, y, z in verts if abs(z) < 1e-6 and math.hypot(x, y) > 0.016]
        if not rim or max(abs(r - ro) for r in rim) > 2e-5:
            nfail += fail(f"bottom rim radius changed: {None if not rim else (min(rim), max(rim))}")
        else:
            print("ok  rim radius exact")

        # Masked band actually moves.
        band = [math.hypot(x, y) for x, y, z in verts if 0.014 < z < 0.026 and math.hypot(x, y) > 0.016]
        if not band or max(band) < ro + 0.0004 or min(band) > ro - 0.0004:
            nfail += fail(f"masked band did not displace: {None if not band else (min(band), max(band))}")
        else:
            print("ok  masked band displaced")

        # Seam: samples at angle ~0 and ~2pi should agree (wrap).
        seam_a = [math.hypot(x, y) for x, y, z in verts if 0.018 < z < 0.022 and math.hypot(x, y) > 0.016 and abs(math.atan2(y, x)) < 0.08]
        seam_b = [math.hypot(x, y) for x, y, z in verts if 0.018 < z < 0.022 and math.hypot(x, y) > 0.016 and abs(abs(math.atan2(y, x)) - math.pi) < 0.08]
        # Continuity around the wrap: neighbouring angles near 0 should not jump by more than strength.
        ring = sorted((math.atan2(y, x), math.hypot(x, y)) for x, y, z in verts if abs(z - 0.02) < 0.0015 and math.hypot(x, y) > 0.016)
        jump = 0.0
        for i in range(len(ring)):
            a0, r0 = ring[i]
            a1, r1 = ring[(i + 1) % len(ring)]
            da = (a1 - a0) % (2 * math.pi)
            if da < 0.3:
                jump = max(jump, abs(r1 - r0))
        if jump > 0.0016:
            nfail += fail(f"seam/ring discontinuity {jump}")
        else:
            print("ok  seam continuous")

        # midlevel 0.5 on a constant 128/255 map is near zero displacement.
        flat = os.path.join(d, "flat.pgm")
        write_pgm(flat, 4, 4, [128] * 16)
        src_m = base + f'p = p | displace_cyl("{flat}", strength=0.002, midlevel=128/255, subdivs=1)\n'
        vm = eval_obj(src_m, d, os.path.join(d, "m.obj"))
        outer = [math.hypot(x, y) for x, y, z in vm if math.hypot(x, y) > 0.016 and 0.005 < z < 0.035]
        if not outer or max(abs(r - ro) for r in outer) > 5e-5:
            nfail += fail(f"midlevel did not cancel: {None if not outer else (min(outer), max(outer))}")
        else:
            print("ok  midlevel cancels")

        # Negative strength engraves.
        src_n = base + f'p = p | displace_cyl("{pgm}", strength=-0.0015, midlevel=0.5, z=(0.008, 0.032), r_min=0.016, subdivs=2)\n'
        vn = eval_obj(src_n, d, os.path.join(d, "n.obj"))
        bandn = [math.hypot(x, y) for x, y, z in vn if 0.014 < z < 0.026 and math.hypot(x, y) > 0.015]
        if not bandn or min(bandn) > ro - 0.0004:
            nfail += fail(f"negative strength did not inset: {None if not bandn else min(bandn)}")
        else:
            print("ok  negative strength insets")

        # PNG path.
        src_p = base + f'p = p | displace_cyl("{png}", strength=0.0015, midlevel=0.5, z=(0.008, 0.032), r_min=0.016, subdivs=2)\n'
        infp = eval_json(src_p, d)
        pp = next(iter(infp["parts"].values()))
        if not pp.get("watertight"):
            nfail += fail(f"png path not watertight: {pp}")
        else:
            print("ok  png height map")

        # z mask: outside the band, outer radius stays ro (away from feather).
        outside = [math.hypot(x, y) for x, y, z in verts if (z < 0.006 or z > 0.034) and math.hypot(x, y) > 0.016]
        if outside and max(abs(r - ro) for r in outside) > 5e-5:
            nfail += fail(f"z mask leaked: {min(outside), max(outside)}")
        else:
            print("ok  z mask holds")

        miss = subprocess.run([BOB, "eval", "-"], input='p = cyl(0.02, 0.04) | displace_cyl("nope.pgm")\n', text=True, capture_output=True, cwd=d)
        if miss.returncode == 0 or "height map" not in (miss.stderr + miss.stdout) and "reading" not in (miss.stderr + miss.stdout):
            nfail += fail(f"missing map: {miss.stderr or miss.stdout}")
        else:
            print("ok  missing map errors")

    print("failed" if nfail else "all ok", nfail)
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
