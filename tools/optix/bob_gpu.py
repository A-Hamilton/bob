"""Render a Bob still on a CUDA device with OptiX."""

import argparse
import ctypes as C
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from bob_scene import read_scene
from setup_scene import prepare

ROOT = Path(__file__).resolve().parent
TIMINGS = ("init_ms", "build_ms", "trace_ms", "denoise_ms", "copy_ms")


class Stats(C.Structure):
    """Keep in sync with scene.h."""

    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        *((key, C.c_float) for key in TIMINGS),
        *((key, C.c_int) for key in ("major", "minor", "ordinal")),
    ]


def load_renderer():
    build = Path(os.environ.get("BOB_OPTIX_BUILD_DIR", ROOT / "build")).resolve()
    library = build / ("bob_optix.dll" if os.name == "nt" else "bob_optix.so")
    kernel = build / "pathtrace.ptx"
    if not library.is_file() or not kernel.is_file():
        raise RuntimeError(f"Build the OptiX renderer in {build} first. See tools/optix/README.md.")
    func = C.CDLL(str(library)).bob_optix_render_v1
    ptr, u = C.c_void_p, C.c_uint
    func.argtypes = [
        C.c_char_p,
        u,  # PTX and size
        ptr,
        ptr,
        ptr,
        u,  # positions, normals, IDs, triangle count
        ptr,
        u,
        ptr,
        u,
        ptr,  # materials, lights, scene
        u,
        u,
        u,
        u,
        u,
        u,
        u,  # dimensions, samples, depth, seed, denoise, device
        ptr,
        C.POINTER(Stats),
    ]
    func.restype = C.c_int
    return func, kernel.read_bytes()


def trace(data, w, h, spp, depth, denoise, device):
    normals, mats, lights, scene, warnings = prepare(data, w, h)
    verts = np.ascontiguousarray(data["vertices"], dtype=np.float32)
    ids = np.ascontiguousarray(data["ids"], dtype=np.uint32)
    n = len(ids)
    if ids.shape != (n,) or verts.shape != (3 * n, 3) or normals.shape != (6 * n, 3):
        raise ValueError("Invalid geometry dimensions")
    if scene.shape != (12, 4) or mats.shape[1:] != (4, 4) or lights.shape[1:] != (4, 4):
        raise ValueError("Invalid scene buffer shapes")
    for array in (verts, normals, scene, mats, lights):
        if array.dtype != np.float32 or not array.flags.c_contiguous:
            raise ValueError("Expected contiguous float32 buffers")
    cfg = data["render"]
    seed = int(cfg.get("seed", 1)) & 0xFFFFFFFF
    curve = str(cfg.get("tonemap", "aces")).lower()
    mode = {"agx": 1, "filmic": 2, "linear": 3, "none": 3, "standard": 3}.get(curve, 0)
    exposure = float(cfg.get("exposure", 0))
    if not -100 <= exposure <= 100:
        raise ValueError("Exposure must be finite and between -100 and 100")
    scene[10] = [2**exposure, mode, 0, 1]
    if scene[9, 0]:
        warnings.append("Transmission and alpha shadows use a simplified model.")

    render, ptx = load_renderer()
    result = np.empty((h, w, 4), np.float32)
    stats = Stats()
    status = render(
        ptx,
        len(ptx),
        verts.ctypes.data,
        normals.ctypes.data,
        ids.ctypes.data,
        n,
        mats.ctypes.data,
        len(mats),
        lights.ctypes.data,
        len(lights),
        scene.ctypes.data,
        w,
        h,
        spp,
        depth,
        seed,
        int(denoise),
        device,
        result.ctypes.data,
        C.byref(stats),
    )
    if status:
        detail = stats.error.decode(errors="replace")
        if "OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND" in detail:
            detail += (
                " Check the NVIDIA OptiX driver. On Windows, build and run the GPU tool "
                "with native Windows Python and keep only Bob in WSL."
            )
        raise RuntimeError(detail)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite GPU output")
    report = {
        "backend": "NVIDIA OptiX",
        "device": stats.device.decode(),
        "compute": f"{stats.major}.{stats.minor}",
        "ordinal": stats.ordinal,
        "triangles": n,
        "lights": len(lights),
        "width": w,
        "height": h,
        "spp": spp,
        "bounces": depth,
        "seed": seed,
        "denoise": denoise,
        "warnings": list(dict.fromkeys(data["warnings"] + warnings)),
    }
    report.update({key: round(getattr(stats, key), 3) for key in TIMINGS})
    report["render_ms"] = round(sum(getattr(stats, key) for key in TIMINGS[1:]), 3)
    report["tonemap_copy_ms"] = report.pop("copy_ms")
    return result, report


def save_png(output, result):
    # Keep an existing PNG intact if encoding or rendering fails.
    frame = np.ascontiguousarray(result[:, :, :3], dtype=np.uint8)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, suffix=".png") as file:
        tmp = Path(file.name)
    try:
        Image.fromarray(frame).save(tmp, compress_level=2)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


def run(args):
    start = time.perf_counter()
    output = args.out.absolute()
    if output.suffix.lower() != ".png":
        raise ValueError("GPU output must be a PNG. Use standard Bob for animation.")
    if not output.parent.is_dir():
        raise ValueError("Output folder does not exist")
    if output.resolve() == args.script.resolve():
        raise ValueError("Choose a distinct output file")
    if not 0 <= args.device <= 0x7FFFFFFF:
        raise ValueError("Expected a nonnegative CUDA device index up to 2147483647")
    if args.size and not re.fullmatch(r"\d+[xX]\d+", args.size):
        raise ValueError("Use --size WIDTHxHEIGHT")

    data = read_scene(args.script)
    after_bob = time.perf_counter()
    cfg = data["render"]
    if cfg.get("frames", 1) > 1:
        raise ValueError("Animated script. Use standard Bob for multiple frames.")
    size = args.size.lower().split("x") if args.size else cfg.get("size", (640, 480))
    w, h = map(int, size)
    spp = args.spp if args.spp is not None else int(cfg.get("spp", 32))
    depth = int(cfg.get("bounces", 6))
    if not (0 < w <= 16384 and 0 < h <= 16384 and w * h <= 67108864):
        raise ValueError("Expected positive dimensions up to 16384 and at most 64 Mi pixels")
    if not (1 <= spp <= 65536 and 0 <= depth <= 64):
        raise ValueError("Expected 1-65536 samples and 0-64 bounces")
    denoise = bool(cfg.get("denoise", True)) and spp < 4096 and not args.no_denoise
    result, report = trace(data, w, h, spp, depth, denoise, args.device)
    after_device = time.perf_counter()
    save_png(output, result)
    end = time.perf_counter()
    report.update(
        ok=True,
        output=str(output),
        bob_scene_ms=round(1000 * (after_bob - start), 3),
        post_png_ms=round(1000 * (end - after_device), 3),
        elapsed_ms=round(1000 * (end - start), 3),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", type=int, default=0, help="visible CUDA device index (default 0)"
    )
    parser.add_argument("--size", metavar="WxH", help="override the script's image size")
    parser.add_argument("--spp", type=int, help="override samples per pixel")
    parser.add_argument("--no-denoise", action="store_true", help="disable OptiX HDR denoising")
    parser.add_argument(
        "--json", action="store_true", help="report timings, device and warnings as JSON"
    )
    parser.add_argument("--out", required=True, type=Path, help="destination PNG")
    parser.add_argument("script", type=Path, help="input Bob script")
    args = parser.parse_args()
    try:
        report = run(args)
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        ArithmeticError,
        MemoryError,
        LookupError,
        AttributeError,
    ) as err:
        if args.json:
            print(json.dumps({"ok": False, "error": str(err)}))
        else:
            print("OptiX render failed:", err, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report))
    else:
        for msg in report["warnings"]:
            print("Warning:", msg, file=sys.stderr)
        print(
            f"{report['device']} | {report['backend']} | {report['width']}x{report['height']} | "
            f"{report['spp']} spp | {report['triangles']} triangles"
        )
        print(
            f"Render {report['render_ms']:.1f} ms | Total {report['elapsed_ms']:.1f} ms | {report['output']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
