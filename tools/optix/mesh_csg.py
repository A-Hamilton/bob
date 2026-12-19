"""Intersect triangulated solid boundaries on CUDA and reconstruct closed meshes."""

import ctypes as C
import struct
import time

import numpy as np

from gpu_runtime import load_gpu

_MAX_FACES = 1 << 23


class _Stats(C.Structure):
    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        *((k, C.c_float) for k in ("init_ms", "compute_ms", "copy_ms")),
        *((k, C.c_uint) for k in ("ordinal", "nverts", "ntris", "crossings", "retried")),
        ("assembly_ms", C.c_float),
        ("validation_ms", C.c_float),
        ("device_assembly", C.c_uint),
        ("preparation_ms", C.c_float),
        ("large_loops", C.c_uint),
    ]


def generate(a, b, operation, device):
    op = ("add", "cut", "intersect").index(operation)
    if type(device) is not int or not 0 <= device <= 0x7FFFFFFF:
        raise ValueError("Invalid CUDA device ordinal")
    if any(t.ndim != 3 or t.shape[1:] != (3, 3) or len(t) < 4 for t in (a, b)):
        raise ValueError("Expected two solid triangle meshes")
    if len(a) + len(b) > _MAX_FACES:
        raise ValueError("Too many Boolean triangles")
    a, b = (np.require(t, np.float64, ["C", "A"]) for t in (a, b))
    lib, ptx = load_gpu("mesh_query.ptx")
    run, free = lib.bob_cuda_mesh_v3, lib.bob_cuda_mesh_free_v1
    p, u = C.c_void_p, C.c_uint
    run.argtypes = [C.c_char_p, u, p, u, p, u, u, u, C.POINTER(p), C.POINTER(p), C.POINTER(_Stats)]
    run.restype = p
    free.argtypes = [p]
    free.restype = None
    v, f, s = p(), p(), _Stats()
    start = time.perf_counter()
    handle = run(
        ptx,
        len(ptx),
        a.ctypes.data,
        len(a),
        b.ctypes.data,
        len(b),
        op,
        device,
        C.byref(v),
        C.byref(f),
        C.byref(s),
    )
    if not handle:
        raise RuntimeError(s.error.decode(errors="replace") + ". Try bob eval without --gpu.")
    try:
        if not v or not f or not 4 <= s.nverts <= s.ntris <= _MAX_FACES:
            raise RuntimeError("Invalid CUDA mesh dimensions")
        vertices = np.ctypeslib.as_array(C.cast(v, C.POINTER(C.c_double)), (s.nverts, 3)).copy()
        faces = np.ctypeslib.as_array(C.cast(f, C.POINTER(u)), (s.ntris, 3)).copy()
    finally:
        free(handle)
    info = {
        "method": "mesh",
        "device": s.device.decode(),
        "ordinal": s.ordinal,
        "crossings": s.crossings,
        "init_ms": s.init_ms,
        "compute_ms": s.compute_ms,
        "copy_ms": s.copy_ms,
        "contact_retry": bool(s.retried),
        "preparation": "CUDA",
        "preparation_ms": s.preparation_ms,
        "large_loops": s.large_loops,
        "assembly": "CUDA" if s.device_assembly else "CPU",
        "validation": "CUDA",
        "assembly_ms": s.assembly_ms,
        "validation_ms": s.validation_ms,
        "mesh_ms": round(1000 * (time.perf_counter() - start), 3),
    }
    return vertices, faces, info


def write_stl(stream, vertices, faces):
    """Stream a large mesh without building a second triangle soup in memory."""
    lib, _ = load_gpu("mesh_query.ptx")
    pack = lib.bob_mesh_stl_v1
    p, u = C.c_void_p, C.c_uint
    pack.argtypes = [p, u, p, u, p]
    pack.restype = C.c_int
    v = np.require(vertices, np.float64, ["C", "A"])
    f = np.require(faces, np.uint32, ["C", "A"])
    if v.shape != (len(v), 3) or f.shape != (len(f), 3) or max(len(v), len(f)) > _MAX_FACES:
        raise ValueError("Invalid STL mesh")
    stream.write(struct.pack("<80sI", b"Bob CUDA", len(f)))
    records = np.empty((min(len(f), 131072), 50), np.uint8)
    for start in range(0, len(f), len(records)):
        batch = f[start : start + len(records)]
        if pack(v.ctypes.data, len(v), batch.ctypes.data, len(batch), records.ctypes.data):
            raise ValueError("Invalid STL triangle")
        stream.write(records[: len(batch)])
