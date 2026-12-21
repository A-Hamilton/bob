#!/usr/bin/env python3
"""Exercise opt-in OBJ vt corner-UV CPU texture mapping with synthetic geometry and HDR tiles.

Set BOB_RENDER_LOCK=/path/to/lock on POSIX if multiple test processes must serialize renders.
Run with: BOB=/path/to/bob python3 bench/test_obj_uv.py
"""

import contextlib
try:
    import fcntl
except ImportError:  # Windows native Python has no fcntl; serialization lock is POSIX-only.
    fcntl = None
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
LOCK_ENV = os.environ.get("BOB_RENDER_LOCK", "").strip()
WIDTH, HEIGHT = 48, 48


@contextlib.contextmanager
def render_lock():
    """Optionally serialize renders when BOB_RENDER_LOCK is explicitly set on POSIX."""
    if fcntl is None or not LOCK_ENV:
        yield
        return
    lock_path = Path(LOCK_ENV)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def write_hdr_grid(path, w, h, rgb_fn):
    """Write a Radiance 32-bit RLE RGBE file (-Y h +X w) with exponent 128 (byte / 256)."""
    data = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii"))
    for y in range(h):
        data.extend((2, 2, (w >> 8) & 0xFF, w & 0xFF))
        row = [(*rgb_fn(x, y), 128) for x in range(w)]
        for ch in range(4):
            # Literal run packets of up to 128 bytes.
            i = 0
            while i < w:
                chunk = row[i:i + 128]
                data.append(len(chunk))
                for px in chunk:
                    data.append(px[ch])
                i += len(chunk)
    path.write_bytes(data)


def write_quadrant_hdr(path, w=8, h=8):
    """Top-left red, top-right green, bottom-left blue, bottom-right yellow (linear RGB)."""
    def rgb(x, y):
        top = y < h // 2
        left = x < w // 2
        if top and left:
            return (200, 16, 16)
        if top and not left:
            return (16, 200, 16)
        if not top and left:
            return (16, 16, 200)
        return (200, 200, 16)
    write_hdr_grid(path, w, h, rgb)


def write_split_hdr(path, w=8, h=4):
    """Non-square image: left half pure red, right half pure blue."""
    write_hdr_grid(path, w, h, lambda x, y: (220, 12, 12) if x < w // 2 else (12, 12, 220))


def write_rough_split_hdr(path, w=8, h=4):
    """Left half rough (0.875), right half glossy (0.0625)."""
    write_hdr_grid(path, w, h, lambda x, y: (224, 224, 224) if x < w // 2 else (16, 16, 16))


def read_y4m_y_rgb(data, width, height):
    """Decode YUV4MPEG2 C420jpeg frame into an approximate list of (Y, Cb, Cr) per pixel."""
    header, marker, pixels = data.split(b"\n", 2)
    assert header.startswith(f"YUV4MPEG2 W{width} H{height} ".encode()), header
    assert marker == b"FRAME", marker
    ysize = width * height
    uvsize = (width // 2) * (height // 2)
    assert len(pixels) == ysize + 2 * uvsize, len(pixels)
    y = pixels[:ysize]
    cb = pixels[ysize:ysize + uvsize]
    cr = pixels[ysize + uvsize:]
    return y, cb, cr


def sample_region_rgb(y4m_planes, width, height, x0, y0, x1, y1):
    """Average BT.601-ish RGB over a rectangle [x0, x1) x [y0, y1) from 4:2:0 planes."""
    y_p, cb_p, cr_p = y4m_planes
    rs = gs = bs = n = 0.0
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            yv = y_p[yy * width + xx]
            cbi = (yy // 2) * (width // 2) + (xx // 2)
            cbv = cb_p[cbi] - 128.0
            crv = cr_p[cbi] - 128.0
            r = yv + 1.402 * crv
            g = yv - 0.344136 * cbv - 0.714136 * crv
            b = yv + 1.772 * cbv
            rs += max(0.0, min(255.0, r))
            gs += max(0.0, min(255.0, g))
            bs += max(0.0, min(255.0, b))
            n += 1.0
    return (rs / n, gs / n, bs / n)


UNIT_QUAD_OBJ = """\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
"""


class ObjUvTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_quadrant_hdr(self.dir / "quad.hdr", 8, 8)
        write_quadrant_hdr(self.dir / "quad_rect.hdr", 16, 4)
        write_split_hdr(self.dir / "split.hdr", 8, 4)
        write_rough_split_hdr(self.dir / "rough.hdr", 8, 4)
        (self.dir / "quad.obj").write_text(UNIT_QUAD_OBJ, encoding="utf-8")

    def run_bob(self, *args):
        return subprocess.run(
            [str(BOB), *args],
            cwd=self.dir,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def render_y4m(self, pipe_src, name="scene.pipe", width=WIDTH, height=HEIGHT, expect_ok=True):
        script = self.dir / name
        script.write_text(pipe_src, encoding="utf-8")
        frame = self.dir / (Path(name).stem + ".y4m")
        frame.unlink(missing_ok=True)
        with render_lock():
            run = self.run_bob("render", "-q", "--out", frame.name, script.name)
        if not expect_ok:
            self.assertNotEqual(run.returncode, 0, f"expected error but succeeded:\n{pipe_src}")
            self.assertFalse(frame.exists(), "output file should not be written on UV error")
            return run
        self.assertEqual(run.returncode, 0, f"render failed: {run.stderr}\n{pipe_src}")
        return read_y4m_y_rgb(frame.read_bytes(), width, height)

    def quad_scene(self, mat_args, obj_name="quad.obj", extra_ops=""):
        return f"""\
p = load("{obj_name}"){extra_ops} | mat("sample", {mat_args})
world(color=(0.7,0.7,0.7),strength=0.8)
camera((0,0,3.2),(0,0,0),fov=42)
render(size=({WIDTH},{HEIGHT}),spp=8,bounces=1,seed=11,threads=1,denoise=false,ground=false)
"""

    def test_uv_orientation_and_non_square_no_aspect_warp(self):
        # Camera at +Z looking at origin with Z-up: +X is right, +Y is up.
        # OBJ v-up: vt (0,1)=top-left(red), (1,1)=top-right(green), (0,0)=bot-left(blue), (1,0)=bot-right(yellow).
        for tex in ("quad.hdr", "quad_rect.hdr"):
            planes = self.render_y4m(self.quad_scene(f'texture="{tex}",uv=true'))
            tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
            tr = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 12, 36, 20)
            bl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 28, 20, 36)
            br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
            self.assertGreater(tl[0], max(tl[1], tl[2]) + 40, (tex, "tl", tl))
            self.assertGreater(tr[1], max(tr[0], tr[2]) + 40, (tex, "tr", tr))
            self.assertGreater(bl[2], max(bl[0], bl[1]) + 40, (tex, "bl", bl))
            self.assertGreater(min(br[0], br[1]), br[2] + 40, (tex, "br", br))

    def test_ignored_short_faces_leave_valid_uvs_intact(self):
        mat = 'texture="quad.hdr",uv=true'
        expected = self.render_y4m(self.quad_scene(mat))
        for face in ("f 1 2", "f 1/0", "f 1/x 2/1", "f 1/1 2/99 bad"):
            with self.subTest(face=face):
                (self.dir / "short.obj").write_text(UNIT_QUAD_OBJ + face + "\n", encoding="utf-8")
                self.assertEqual(self.render_y4m(self.quad_scene(mat, "short.obj")), expected)

    def test_default_triplanar_preserved_and_differs_from_uv(self):
        tri_default = self.render_y4m(self.quad_scene('texture="quad_rect.hdr",tscale=1'))
        tri_explicit = self.render_y4m(self.quad_scene('texture="quad_rect.hdr",tscale=1,uv=false'))
        uv_mapped = self.render_y4m(self.quad_scene('texture="quad_rect.hdr",tscale=1,uv=true'))
        self.assertEqual(tri_default, tri_explicit)
        diffs = sum(a != b for a, b in zip(tri_default[0], uv_mapped[0]))
        self.assertGreater(diffs, 100)

    def test_uv_seam_survives_weld_and_smooth_normals(self):
        # Two quads share vertices 2 and 3 (x=0). Left quad maps UV [0.6, 0.9] (blue half of split.hdr);
        # right quad maps UV [0.1, 0.4] (red half of split.hdr). Smooth normals must not blur the seam.
        (self.dir / "seam.obj").write_text("""\
v -1 -1 0
v  0 -1 0
v  0  1 0
v -1  1 0
v  1 -1 0
v  1  1 0
vt 0.6 0.0
vt 0.9 0.0
vt 0.9 1.0
vt 0.6 1.0
vt 0.1 0.0
vt 0.4 0.0
vt 0.4 1.0
vt 0.1 1.0
f 1/1 2/2 3/3 4/4
f 2/5 5/6 6/7 3/8
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="seam.obj", extra_ops=" | smooth(180)"))
        left = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 20, 20, 28)
        right = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 20, 36, 28)
        self.assertGreater(left[2], left[0] + 40, ("seam left should be blue", left))
        self.assertGreater(right[0], right[2] + 40, ("seam right should be red", right))

    def test_negative_vt_indices_and_3_component_vt(self):
        (self.dir / "neg.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.0 0.0 0.5
vt 1.0 0.0 0.5
vt 1.0 1.0 0.5
vt 0.0 1.0 0.5
f 1/-4 2/-3 3/-2 4/-1
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="neg.obj"))
        tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], tl[2] + 40, tl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)

    def test_uv_repeat_wrapping_matches_unit_square(self):
        (self.dir / "wrap.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt  1.0 -1.0
vt  2.0 -1.0
vt  2.0  0.0
vt  1.0  0.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        unit = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="quad.obj"))
        wrapped = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="wrap.obj"))
        tl = sample_region_rgb(wrapped, WIDTH, HEIGHT, 12, 12, 20, 20)
        tr = sample_region_rgb(wrapped, WIDTH, HEIGHT, 28, 12, 36, 20)
        bl = sample_region_rgb(wrapped, WIDTH, HEIGHT, 12, 28, 20, 36)
        br = sample_region_rgb(wrapped, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], max(tl[1], tl[2]) + 40, tl)
        self.assertGreater(tr[1], max(tr[0], tr[2]) + 40, tr)
        self.assertGreater(bl[2], max(bl[0], bl[1]) + 40, bl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)
        # Wrapped coordinates should match unit UV closely (up to fp rounding in floor).
        max_diff = max(abs(a - b) for a, b in zip(unit[0], wrapped[0]))
        self.assertLessEqual(max_diff, 1, max_diff)

    def test_negative_scale_winding_reversal_keeps_corner_uvs(self):
        # scale(-1, 1, 1) flips left/right AND reverses face winding in lockstep.
        planes = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', extra_ops=" | scale(-1, 1, 1)"))
        left = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 20, 20, 28)
        right = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 20, 36, 28)
        # Original: left=red, right=blue. Mirrored across X: left=blue, right=red.
        self.assertGreater(left[2], left[0] + 40, left)
        self.assertGreater(right[0], right[2] + 40, right)

    def test_nonconvex_ear_clip_warped_quad_and_collinear_fan(self):
        # L-shaped non-convex polygon (ear_clip path) using split.hdr.
        (self.dir / "lshape.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  0 0
v  0  0 0
v  0  1 0
v -1  1 0
vt 0.1 0.1
vt 0.9 0.1
vt 0.9 0.5
vt 0.5 0.5
vt 0.5 0.9
vt 0.1 0.9
f 1/1 2/2 3/3 4/4 5/5 6/6
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="lshape.obj"))
        left_top = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        right_bot = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(left_top[0], left_top[2] + 40, left_top)
        self.assertGreater(right_bot[2], right_bot[0] + 40, right_bot)

        # Convex quad with collinear midpoint on bottom edge (centroid fan path).
        (self.dir / "tjunc.obj").write_text("""\
v -1 -1 0
v  0 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0 0
vt 0.5 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4 5/5
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="tjunc.obj"))
        tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], tl[2] + 40, tl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)

        # Warped (non-planar) quad (quad_halves path).
        (self.dir / "warped.obj").write_text("""\
v -1 -1  0.0
v  1 -1  0.3
v  1  1  0.0
v -1  1  0.3
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="warped.obj"))
        tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], tl[2] + 40, tl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)

    def test_uv_roughness_map_and_mixed_scene(self):
        src = f"""\
p = load("quad.obj") | move(-0.6, 0, 0) | scale(0.5, 0.9, 1) | mat("metal", color=(0.9,0.9,0.9), metallic=1, rough_tex="rough.hdr", uv=true)
q = box(0.8, 1.4, 0.1, at=(0.8, 0, 0)) | mat("tri", texture="split.hdr", tscale=0.5)
world(color=(0.3,0.3,0.3),strength=0.4)
light("area",at=(0,-1.5,2.5),look=(0,0,0),size=1.2,power=40)
camera((0,-1.2,3.0),(0,0,0),fov=48)
render(size=({WIDTH},{HEIGHT}),spp=8,bounces=2,seed=5,threads=1,denoise=false,ground=false)
"""
        planes = self.render_y4m(src)
        # Just check both sides render distinctly from a uniform-roughness control.
        src_flat = src.replace('rough_tex="rough.hdr", uv=true', "roughness=0.875")
        flat = self.render_y4m(src_flat, name="flat.pipe")
        self.assertGreater(sum(a != b for a, b in zip(planes[0], flat[0])), 80)

    def test_error_on_missing_partial_invalid_lost_and_unsupported_paths(self):
        # Procedural mesh with uv=true
        r = self.render_y4m(f"""\
b = box(1,1,1) | mat("m", texture="quad.hdr", uv=true)
camera((2,-2,2),(0,0,0))
render(size=({WIDTH},{HEIGHT}),spp=1,threads=1,ground=false)
""", name="err_proc.pipe", expect_ok=False)
        self.assertIn("uv=true", r.stderr)

        # Ground plane with uv=true
        r = self.render_y4m(f"""\
p = load("quad.obj") | mat("m", texture="quad.hdr", uv=true)
ground(texture="quad.hdr", uv=true)
camera((2,-2,2),(0,0,0))
render(size=({WIDTH},{HEIGHT}),spp=1,threads=1,ground=true)
""", name="err_ground.pipe", expect_ok=False)
        self.assertIn("ground", r.stderr)

        # bump_tex with uv=true
        r = self.render_y4m(self.quad_scene('bump_tex="quad.hdr",uv=true'), name="err_bump.pipe", expect_ok=False)
        self.assertIn("bump_tex", r.stderr)

        # OBJ without vt
        (self.dir / "no_vt.obj").write_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3 4\n", encoding="utf-8")
        self.render_y4m(self.quad_scene('texture="quad.hdr"', obj_name="no_vt.obj"), name="ok_no_vt.pipe", expect_ok=True)
        r = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="no_vt.obj"), name="err_no_vt.pipe", expect_ok=False)
        self.assertIn("requires UV", r.stderr)

        # Partial vt: succeeds without uv=true (legacy behavior preserved), errors with uv=true.
        (self.dir / "partial.obj").write_text("""\
v -1 -1 0
v  0 -1 0
v  0  1 0
v -1  1 0
v  1 -1 0
v  1  1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
f 2 5 6 3
""", encoding="utf-8")
        self.render_y4m(self.quad_scene('texture="quad.hdr"', obj_name="partial.obj"), name="ok_partial_tri.pipe", expect_ok=True)
        r = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="partial.obj"), name="err_partial.pipe", expect_ok=False)
        self.assertIn("partial", r.stderr)

        # Out-of-range vt index: succeeds without uv=true, errors with uv=true.
        (self.dir / "oob_vt.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0 0
f 1/1 2/99 3/1 4/1
""", encoding="utf-8")
        self.render_y4m(self.quad_scene('texture="quad.hdr"', obj_name="oob_vt.obj"), name="ok_oob_tri.pipe", expect_ok=True)
        r = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="oob_vt.obj"), name="err_oob.pipe", expect_ok=False)
        self.assertIn("invalid", r.stderr)

        # Non-finite vt coordinate: errors with uv=true.
        (self.dir / "nan_vt.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0 0
vt nan 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        r = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="nan_vt.obj"), name="err_nan.pipe", expect_ok=False)
        self.assertIn("invalid", r.stderr)

        # Topology-changing ops lose UVs and fail loudly with uv=true.
        (self.dir / "cube.obj").write_text("""\
v -1 -1 -1
v  1 -1 -1
v  1  1 -1
v -1  1 -1
v -1 -1  1
v  1 -1  1
v  1  1  1
v -1  1  1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 4/4 3/3 2/2
f 5/1 6/2 7/3 8/4
f 1/1 2/2 6/3 5/4
f 2/1 3/2 7/3 6/4
f 3/1 4/2 8/3 7/4
f 4/1 1/2 5/3 8/4
""", encoding="utf-8")
        for label, op in (
            ("cut", " | cut(box(0.5,0.5,3))"),
            ("subsurf", " | subsurf(1)"),
            ("deform", " | deform(twist, axis=z, angle=20)"),
            ("bevel", " | bevel(all, 0.1)"),
        ):
            r = self.render_y4m(
                self.quad_scene('texture="quad.hdr",uv=true', obj_name="cube.obj", extra_ops=op),
                name=f"err_{label}.pipe",
                expect_ok=False,
            )
            self.assertIn("lost", r.stderr, (label, r.stderr))

        # join(uv_obj, box()) -> partial error with uv=true.
        r = self.render_y4m(f"""\
a = load("quad.obj")
b = box(0.5,0.5,0.5,at=(2,0,0))
c = join(a, b) | mat("m", texture="quad.hdr", uv=true)
camera((0,0,5),(0,0,0))
render(size=({WIDTH},{HEIGHT}),spp=1,threads=1,ground=false)
""", name="err_join_mix.pipe", expect_ok=False)
        self.assertIn("partial", r.stderr)

        # join(uv_obj, uv_obj) -> succeeds!
        self.render_y4m(f"""\
a = load("quad.obj") | move(-1.2, 0, 0)
b = load("quad.obj") | move(1.2, 0, 0)
c = join(a, b) | mat("m", texture="quad.hdr", uv=true)
camera((0,0,5),(0,0,0))
render(size=({WIDTH},{HEIGHT}),spp=2,threads=1,ground=false)
""", name="ok_join_uv.pipe", expect_ok=True)

    def test_same_path_cache_reuse_and_bvh_reordered_grid(self):
        # Same OBJ path loaded three ways in one scene: UV-mapped, triplanar, and yup+UV.
        src = f"""\
a = load("quad.obj") | move(-1.3, 0, 0) | scale(0.55, 0.55, 1) | mat("uv", texture="quad.hdr", uv=true)
b = load("quad.obj") | move(0.0, 0, 0) | scale(0.55, 0.55, 1) | mat("tri", texture="quad.hdr", tscale=0.5)
c = load("quad.obj", yup=true) | move(1.3, 0, 0) | rot(90, 0, 0) | scale(0.55, 0.55, 1) | mat("yupuv", texture="quad.hdr", uv=true)
world(color=(0.7,0.7,0.7),strength=0.8)
camera((0,0,4.5),(0,0,0),fov=48)
render(size=({WIDTH},{HEIGHT}),spp=4,bounces=1,seed=13,threads=1,denoise=false,ground=false)
"""
        planes = self.render_y4m(src, name="cache_mix.pipe")
        src_all_tri = src.replace(", uv=true", ", uv=false")
        all_tri = self.render_y4m(src_all_tri, name="cache_tri.pipe")
        self.assertGreater(sum(x != y for x, y in zip(planes[0], all_tri[0])), 80)

        # 4x4 grid of quads (32 triangles) so BVH SAH splits and reorders tris/attrs/uvs together.
        lines = []
        vidx = 1
        tidx = 1
        faces = []
        for gy in range(4):
            for gx in range(4):
                x0 = -1.0 + 0.5 * gx
                y0 = -1.0 + 0.5 * gy
                x1, y1 = x0 + 0.5, y0 + 0.5
                # Checkerboard quadrant selection: even cells map blue-ish [0.1,0.4], odd cells red-ish [0.6,0.9]
                if (gx + gy) % 2 == 0:
                    u0, u1 = 0.6, 0.9
                else:
                    u0, u1 = 0.1, 0.4
                lines += [
                    f"v {x0} {y0} 0",
                    f"v {x1} {y0} 0",
                    f"v {x1} {y1} 0",
                    f"v {x0} {y1} 0",
                    f"vt {u0} 0.1",
                    f"vt {u1} 0.1",
                    f"vt {u1} 0.9",
                    f"vt {u0} 0.9",
                ]
                faces.append(f"f {vidx}/{tidx} {vidx+1}/{tidx+1} {vidx+2}/{tidx+2} {vidx+3}/{tidx+3}")
                vidx += 4
                tidx += 4
        (self.dir / "grid16.obj").write_text("\n".join(lines + faces) + "\n", encoding="utf-8")
        gp = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="grid16.obj"), name="grid16.pipe")
        # Cell (0, 3) top-left -> even? 0+3=3 (odd) -> red. Cell (3, 3) top-right -> 3+3=6 (even) -> blue.
        tl = sample_region_rgb(gp, WIDTH, HEIGHT, 10, 10, 15, 15)
        tr = sample_region_rgb(gp, WIDTH, HEIGHT, 33, 10, 38, 15)
        self.assertGreater(tl[0], tl[2] + 35, ("grid top-left should be red", tl))
        self.assertGreater(tr[2], tr[0] + 35, ("grid top-right should be blue", tr))

    def test_empty_vt_and_inline_comment_preserve_indices(self):
        # Empty `vt` line must keep an invalid slot so later 1-based indices do not shift.
        (self.dir / "empty_vt_shift.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/2 2/3 3/4 4/5
""", encoding="utf-8")
        ref = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="quad.obj"), name="ev_ref.pipe")
        shifted = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="empty_vt_shift.obj"), name="ev_ok.pipe")
        self.assertEqual(ref, shifted)

        # Direct reference to the empty `vt` slot must fail as invalid.
        (self.dir / "empty_vt_ref.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt
vt 0 1
f 1/1 2/1 3/1 4/1
""", encoding="utf-8")
        r = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="empty_vt_ref.obj"), name="ev_err.pipe", expect_ok=False)
        self.assertIn("invalid", r.stderr)

        # Glued `vt#nospace` comment must also keep an invalid slot (no shift, direct ref errors).
        (self.dir / "vt_nospace_shift.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt#nospace
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vt 0.25 0.25
f 1/2 2/3 3/4 4/5
""", encoding="utf-8")
        ns_ok = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="vt_nospace_shift.obj"), name="ns_ok.pipe")
        self.assertEqual(ref, ns_ok)
        (self.dir / "vt_nospace_ref.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt#nospace
vt 0 1
f 1/1 2/1 3/1 4/1
""", encoding="utf-8")
        r_ns = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="vt_nospace_ref.obj"), name="ns_err.pipe", expect_ok=False)
        self.assertIn("invalid", r_ns.stderr)

        # Inline `#` comment on 1-component `vt u # note` must still parse as (u, 0).
        (self.dir / "vt_comment.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.1 # left u
vt 0.9 # right u
vt 0.9 1.0 # top right
vt 0.1 1.0 # top left
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        cp = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="vt_comment.obj"), name="vt_cmt.pipe")
        left = sample_region_rgb(cp, WIDTH, HEIGHT, 12, 20, 20, 28)
        right = sample_region_rgb(cp, WIDTH, HEIGHT, 28, 20, 36, 28)
        self.assertGreater(left[0], left[2] + 40, left)
        self.assertGreater(right[2], right[0] + 40, right)

    def test_periodic_wrap_border_and_non_square_tiles(self):
        # Note: decode_hdr requires w.min(h) >= 2, so use 2x2 / 4x2 repeating tiles.
        write_hdr_grid(self.dir / "row2.hdr", 2, 2, lambda x, y: (220, 12, 12) if x == 0 else (12, 12, 220))
        write_hdr_grid(self.dir / "col2.hdr", 4, 2, lambda x, y: (220, 12, 12) if y == 0 else (12, 12, 220))
        # Centered on u=0 ([-0.5, 0.5]) so the exact middle must blend red and blue (no clamp cliff).
        (self.dir / "u0.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt -0.5 0.0
vt  0.5 0.0
vt  0.5 1.0
vt -0.5 1.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        p_u0 = self.render_y4m(self.quad_scene('texture="row2.hdr",uv=true', obj_name="u0.obj"), name="wrap_u0.pipe")
        mid = sample_region_rgb(p_u0, WIDTH, HEIGHT, WIDTH // 2 - 1, HEIGHT // 2 - 1, WIDTH // 2 + 1, HEIGHT // 2 + 1)
        self.assertGreater(mid[0], 70, mid)
        self.assertGreater(mid[2], 70, mid)
        # Integer boundary u=1.0 must match u=0.0 identically.
        (self.dir / "u1.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.5 0.0
vt 1.5 0.0
vt 1.5 1.0
vt 0.5 1.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        p_u1 = self.render_y4m(self.quad_scene('texture="row2.hdr",uv=true', obj_name="u1.obj"), name="wrap_u1.pipe")
        self.assertEqual(p_u0, p_u1)
        # Non-square 4x2 tile must still render cleanly without indexing errors.
        p_c2 = self.render_y4m(self.quad_scene('texture="col2.hdr",uv=true', obj_name="quad.obj"), name="col2.pipe")
        top = sample_region_rgb(p_c2, WIDTH, HEIGHT, 20, 12, 28, 20)
        bot = sample_region_rgb(p_c2, WIDTH, HEIGHT, 20, 28, 28, 36)
        self.assertGreater(top[0], top[2] + 40, top)
        self.assertGreater(bot[2], bot[0] + 40, bot)

        # Roughness map with periodic wrap across u=0 must differ from uniform rough=0.875.
        write_hdr_grid(self.dir / "rrow2.hdr", 2, 2, lambda x, y: (224, 224, 224) if x == 0 else (24, 24, 24))
        rp = self.render_y4m(self.quad_scene('metallic=1,rough_tex="rrow2.hdr",uv=true', obj_name="u0.obj"), name="rwrap_u0.pipe")
        rf = self.render_y4m(self.quad_scene("metallic=1,roughness=0.875", obj_name="u0.obj"), name="rwrap_flat.pipe")
        self.assertGreater(sum(a != b for a, b in zip(rp[0], rf[0])), 60)

        # Constant boundary U=0.0 across a 2x2 red/blue tile matches uniform midpoint (116, 12, 116).
        write_hdr_grid(self.dir / "mid_rb.hdr", 2, 2, lambda x, y: (116, 12, 116))
        (self.dir / "const_u0.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.0 0.0
vt 0.0 0.0
vt 0.0 1.0
vt 0.0 1.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        cu0 = self.render_y4m(self.quad_scene('texture="row2.hdr",uv=true', obj_name="const_u0.obj"), name="cu0.pipe")
        cmid = self.render_y4m(self.quad_scene('texture="mid_rb.hdr",uv=true', obj_name="quad.obj"), name="cmid.pipe")
        self.assertEqual(cu0, cmid)

    def test_join_isolation_and_linear_accumulation_states(self):
        # Cache isolation: reversing and joining copies must leave the cached original untouched.
        src = f"""\
a = load("quad.obj")
b = join([a | scale(-1, 1, 1) | move(-1.2, 0, 0), a | move(1.2, 0, 0)]) | mat("m", texture="split.hdr", uv=true)
c = a | move(0, 0, 0) | scale(0.4, 0.4, 1) | mat("orig", texture="split.hdr", uv=true)
world(color=(0.7,0.7,0.7),strength=0.8)
camera((0,0,5.2),(0,0,0),fov=46)
render(size=({WIDTH},{HEIGHT}),spp=4,bounces=1,seed=17,threads=1,denoise=false,ground=false)
"""
        planes = self.render_y4m(src, name="join_iso.pipe")
        # Left copy (mirrored X): left edge blue, right edge red.
        # Middle copy (original a): left red, right blue.
        # Right copy (normal): left red, right blue.
        left_copy_l = sample_region_rgb(planes, WIDTH, HEIGHT, 5, 22, 8, 26)
        left_copy_r = sample_region_rgb(planes, WIDTH, HEIGHT, 15, 22, 18, 26)
        right_copy_l = sample_region_rgb(planes, WIDTH, HEIGHT, 30, 22, 33, 26)
        right_copy_r = sample_region_rgb(planes, WIDTH, HEIGHT, 40, 22, 43, 26)
        self.assertGreater(left_copy_l[2], left_copy_l[0] + 25, ("mirrored left copy should have blue on left", left_copy_l))
        self.assertGreater(left_copy_r[0], left_copy_r[2] + 25, ("mirrored left copy should have red on right", left_copy_r))
        self.assertGreater(right_copy_l[0], right_copy_l[2] + 25, ("right copy should have red on left", right_copy_l))
        self.assertGreater(right_copy_r[2], right_copy_r[0] + 25, ("right copy should have blue on right", right_copy_r))

        # Mixed join state propagation: UV+UV+invalid -> invalid; UV+UV+lost -> lost; UV+UV+none -> partial.
        (self.dir / "bad_vt.obj").write_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nvt 0 0\nf 1/1 2/99 3/1\n", encoding="utf-8")
        r_inv = self.render_y4m(f"""\
a = load("quad.obj")
b = join([a, a | move(2.5,0,0), load("bad_vt.obj") | move(5,0,0)]) | mat("m", texture="quad.hdr", uv=true)
camera((0,0,6),(0,0,0))
render(size=(16,16),spp=1,threads=1,ground=false)
""", name="join_inv.pipe", expect_ok=False)
        self.assertIn("invalid", r_inv.stderr)

        r_lost = self.render_y4m(f"""\
a = load("quad.obj")
c = load("quad.obj") | deform(twist, axis=z, angle=15)
b = join([a, a | move(2.5,0,0), c | move(5,0,0)]) | mat("m", texture="quad.hdr", uv=true)
camera((0,0,6),(0,0,0))
render(size=(16,16),spp=1,threads=1,ground=false)
""", name="join_lost.pipe", expect_ok=False)
        self.assertIn("lost", r_lost.stderr)

        r_part = self.render_y4m(f"""\
a = load("quad.obj")
b = join([a, a | move(2.5,0,0), box(0.5,0.5,0.5,at=(5,0,0))]) | mat("m", texture="quad.hdr", uv=true)
camera((0,0,6),(0,0,0))
render(size=(16,16),spp=1,threads=1,ground=false)
""", name="join_part.pipe", expect_ok=False)
        self.assertIn("partial", r_part.stderr)

    def test_large_csg_boolean_near_and_bevel_revolve_lose_uvs(self):
        # 683 disjoint unit cubes = 4,098 quads (>= 4,096 triggers CSG boolean_near in-place mutation).
        lines = ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1"]
        for i in range(683):
            x = i * 3.0
            lines += [
                f"v {x} 0 0", f"v {x+1} 0 0", f"v {x+1} 1 0", f"v {x} 1 0",
                f"v {x} 0 1", f"v {x+1} 0 1", f"v {x+1} 1 1", f"v {x} 1 1",
            ]
            b = i * 8 + 1
            lines += [
                f"f {b}/1 {b+3}/4 {b+2}/3 {b+1}/2",
                f"f {b+4}/1 {b+5}/2 {b+6}/3 {b+7}/4",
                f"f {b}/1 {b+1}/2 {b+5}/3 {b+4}/4",
                f"f {b+1}/1 {b+2}/2 {b+6}/3 {b+5}/4",
                f"f {b+2}/1 {b+3}/2 {b+7}/3 {b+6}/4",
                f"f {b+3}/1 {b}/2 {b+4}/3 {b+7}/4",
            ]
        (self.dir / "c683.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")
        r = self.render_y4m(f"""\
p = load("c683.obj") | cut(box(1, 2, 2, at=(0, 0.5, 0.5))) | mat("m", texture="quad.hdr", uv=true)
camera((2, -2, 2), (0, 0, 0))
render(size=({WIDTH},{HEIGHT}),spp=1,threads=1,ground=false)
""", name="err_c683.pipe", expect_ok=False)
        self.assertIn("lost", r.stderr)

        # Exact revolve() topology with vertex-0 bottom fan and sharp selector triggers bevel_revolve().
        # Use .17g precision so the round-trip check inside bevel_revolve() passes (<= diag * 1e-10).
        import math
        segs = 16
        rings = [(0.8, 0.0), (0.8, 0.4), (0.5, 0.4), (0.5, 0.9)]

        def build_stepped_obj(fmt):
            rl = ["v 0 0 0"]
            for rad, z in rings:
                for s in range(segs):
                    a = 2.0 * math.pi * s / segs
                    rl.append(f"v {format(rad * math.cos(a), fmt)} {format(rad * math.sin(a), fmt)} {format(z, fmt)}")
            rl.append(f"v 0 0 {format(0.9, fmt)}")
            rl += ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1"]
            # Bottom cap fan starting at vertex index 0 (OBJ 1) matching revolve(&p, n, 0.0).
            for s in range(segs):
                s2 = (s + 1) % segs
                rl.append(f"f 1/1 {2 + s2}/2 {2 + s}/3")
            for ri in range(len(rings) - 1):
                for s in range(segs):
                    s2 = (s + 1) % segs
                    a = 2 + ri * segs + s
                    b = 2 + ri * segs + s2
                    c = 2 + (ri + 1) * segs + s2
                    d = 2 + (ri + 1) * segs + s
                    rl.append(f"f {a}/1 {b}/2 {c}/3 {d}/4")
            tc = 2 + len(rings) * segs
            top_base = 2 + (len(rings) - 1) * segs
            for s in range(segs):
                s2 = (s + 1) % segs
                rl.append(f"f {top_base + s}/1 {top_base + s2}/2 {tc}/3")
            return "\n".join(rl) + "\n"

        (self.dir / "stepped.obj").write_text(build_stepped_obj(".17g"), encoding="utf-8")
        (self.dir / "stepped_6f.obj").write_text(build_stepped_obj(".6f"), encoding="utf-8")

        def eval_part(name, src):
            pf = self.dir / name
            pf.write_text(src, encoding="utf-8")
            run = self.run_bob("eval", "--json", "--full", pf.name)
            self.assertEqual(run.returncode, 0, run.stderr)
            return json.loads(run.stdout)["parts"]["p"]

        # Confirm stepped.obj (.17g) matches native revolve() bevel geometry and differs from the
        # generic bevel() fallback taken by stepped_6f.obj (.6f).
        native = eval_part(
            "rev_native.pipe",
            "p = revolve([(0,0),(0.8,0),(0.8,0.4),(0.5,0.4),(0.5,0.9),(0,0.9)], segs=16) | bevel(sharp, 0.05, segs=3)\n",
        )
        fast = eval_part("rev_17g.pipe", 'p = load("stepped.obj") | bevel(sharp, 0.05, segs=3)\n')
        fallback = eval_part("rev_6f.pipe", 'p = load("stepped_6f.obj") | bevel(sharp, 0.05, segs=3)\n')
        for key in ("faces", "verts", "tris", "watertight", "genus"):
            self.assertEqual(fast[key], native[key], (key, fast[key], native[key]))
        self.assertAlmostEqual(fast["volume"], native["volume"], places=12)
        self.assertNotEqual(fast["faces"], fallback["faces"], (fast, fallback))
        self.assertNotEqual(fast["verts"], fallback["verts"], (fast, fallback))

        r = self.render_y4m(f"""\
p = load("stepped.obj") | bevel(sharp, 0.05, segs=3) | mat("m", texture="quad.hdr", uv=true)
camera((2, -2, 2), (0, 0, 0))
render(size=({WIDTH},{HEIGHT}),spp=1,threads=1,ground=false)
""", name="err_bevel_rev.pipe", expect_ok=False)
        self.assertIn("lost", r.stderr)

    def test_glb_export_warns_that_uvs_are_omitted(self):
        script = self.dir / "export_uv.pipe"
        script.write_text('p = load("quad.obj") | mat("m", texture="quad.hdr", uv=true)\n', encoding="utf-8")
        out = self.dir / "out.glb"
        run = self.run_bob("eval", "--json", "--out", out.name, script.name)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(out.exists())
        data = json.loads(run.stdout)
        self.assertTrue(data["ok"])
        self.assertTrue(any("uv=true" in w for w in data.get("warnings", [])), data)

        # Multi-frame eval + render must still retain the export warning (not cleared by reset).
        mf = self.dir / "export_uv_mf.pipe"
        mf.write_text(f"""\
p = load("quad.obj") | mat("m", texture="quad.hdr", uv=true)
camera((0,0,3.2),(0,0,0),fov=42)
render(size=(16,16),spp=1,frames=2,fps=2,threads=1,denoise=false,ground=false)
""", encoding="utf-8")
        with render_lock():
            run_mf = self.run_bob("eval", "--json", "--out", "mf.glb", "--render", "mf.png", mf.name)
        self.assertEqual(run_mf.returncode, 0, run_mf.stderr)
        data_mf = json.loads(run_mf.stdout)
        self.assertTrue(any("uv=true" in w for w in data_mf.get("warnings", [])), data_mf)


if __name__ == "__main__":
    unittest.main()
