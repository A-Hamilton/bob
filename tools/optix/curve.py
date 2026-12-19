"""Indexed CUDA meshes for radial gear blanks and perpendicular pipe junctions."""

import ctypes as C
import math

from gpu_runtime import load_gpu


class _Stats(C.Structure):
    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        *((k, C.c_float) for k in ("init_ms", "compute_ms", "copy_ms")),
        *((k, C.c_uint) for k in ("ordinal", "nverts", "ntris")),
    ]


def _capacity(kind, values):
    if not all(type(x) in (int, float) and math.isfinite(x) for x in values):
        raise ValueError("Expected finite numeric curve parameters")
    if kind == "tee" and len(values) == 7:
        n = values[6]
        if n != int(n) or not 4 <= n <= 4096 or n % 4:
            raise ValueError("Tee segments must be a multiple of four from 4 to 4096")
        return 64 * int(n), 96 * int(n)
    if kind == "gear" and len(values) == 15:
        root, teeth, bevel, bore = (values[k] for k in (2, 3, 8, 10))
        if (
            any(n != int(n) or not 1 <= n <= 4096 for n in (root, teeth, bevel, bore))
            or teeth > 256
            or bevel > 256
        ):
            raise ValueError("Invalid gear resolution or tooth count")
        n = int(root + teeth * (4 * bevel + 12) + 3 * bore)
        return 8 * n, 16 * n
    raise ValueError("Expected gear or tee parameters")


def generate(kind, values, device):
    import numpy as np

    nv, nf = _capacity(kind, values)
    if type(device) is not int or not 0 <= device <= 0x7FFFFFFF:
        raise ValueError("Invalid CUDA device ordinal")
    lib, ptx = load_gpu(kind + ".ptx")
    fn = getattr(lib, "bob_cuda_" + kind + "_v1")
    p, u = C.c_void_p, C.c_uint
    fn.argtypes = [C.c_char_p, u, p, u, p, p, C.POINTER(_Stats)]
    fn.restype = C.c_int
    stats = _Stats()
    v = np.empty((nv, 3), np.float64)
    f = np.empty((nf, 3), np.uint32)
    args = (C.c_double * len(values))(*values)
    if fn(ptx, len(ptx), args, device, v.ctypes.data, f.ctypes.data, C.byref(stats)):
        raise RuntimeError(stats.error.decode(errors="replace"))
    if not 0 < stats.nverts <= nv or not 0 < stats.ntris <= nf:
        raise RuntimeError("Invalid CUDA curve mesh lengths")
    v, f = v[: stats.nverts], f[: stats.ntris]
    if not np.isfinite(v).all() or f.max() >= len(v):
        raise RuntimeError("Invalid CUDA curve mesh")
    info = {key: getattr(stats, key) for key in ("ordinal", "init_ms", "compute_ms", "copy_ms")}
    info.update(device=stats.device.decode(errors="replace"), operation=kind, triangles=len(f))
    return v, f, info
