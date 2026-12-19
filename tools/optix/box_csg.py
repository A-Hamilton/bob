"""Exact CUDA Booleans between two sets of axis-aligned boxes."""

import ctypes as C
import math

import numpy as np

from gpu_runtime import load_gpu

_OPS = {"add": 0, "cut": 1, "intersect": 2}


class _Stats(C.Structure):
    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        *((key, C.c_float) for key in ("init_ms", "compute_ms", "copy_ms")),
        *((key, C.c_uint) for key in ("ordinal", "ntris")),
    ]


def _compress(a, b):
    for group in (a, b):
        if group.ndim != 3 or group.shape[1:] != (2, 3) or not len(group):
            raise ValueError("Expected nonempty box operands shaped (N, 2, 3)")
    if len(a) + len(b) > 1 << 20:
        raise ValueError("Too many input boxes")
    boxes = np.concatenate((a, b))
    if not np.isfinite(boxes).all() or np.any(boxes[:, 0] >= boxes[:, 1]):
        raise ValueError("Boxes need finite coordinates and strictly positive extents")
    indices = np.empty(boxes.shape, np.uint32, order="C")
    axes = []
    for axis in range(3):
        coords, inverse = np.unique(boxes[:, :, axis], return_inverse=True)
        axes.append(coords)
        indices[:, :, axis] = inverse.reshape(-1, 2)
    dims = tuple(len(axis) - 1 for axis in axes)
    if math.prod(dims) > 1 << 24:
        raise ValueError("Compressed box grid exceeds 16 Mi cells")
    return axes, dims, indices


def _compact(axes, faces):
    """Drop unused plane intersections and retain the original endpoint values."""
    x, y, z = axes
    used = np.zeros(len(x) * len(y) * len(z), dtype=bool)
    if faces.max() >= len(used):
        raise RuntimeError("Invalid CUDA box mesh index")
    used[faces] = True
    ids = np.flatnonzero(used).astype(np.uint32)
    vertices = np.empty((len(ids), 3), np.float64)
    vertices[:, 0] = x[ids % len(x)]
    vertices[:, 1] = y[ids // len(x) % len(y)]
    vertices[:, 2] = z[ids // (len(x) * len(y))]
    remap = np.empty(len(used), np.uint32)
    remap[ids] = np.arange(len(ids), dtype=np.uint32)
    return vertices, remap[faces]


def generate(a, b, op, device):
    """Return float64 positions, uint32 triangle indices and GPU diagnostics.

    Each input is a union of boxes with corners stored as [lower, upper].
    The GPU classifies the intervals delimited by the actual face coordinates.
    """
    if op not in _OPS:
        raise ValueError("Expected add, cut or intersect")
    if not 0 <= device <= 0x7FFFFFFF:
        raise ValueError("Invalid CUDA device ordinal")
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    axes, dims, bounds = _compress(a, b)
    cells = math.prod(dims)
    faces = np.empty((min(12 * cells, 1 << 23), 3), np.uint32)
    lib, ptx = load_gpu("box_csg.ptx")
    fn = lib.bob_cuda_box_csg_v1
    p, u = C.c_void_p, C.c_uint
    fn.argtypes = [C.c_char_p, u, p, u, u, u, u, u, u, u, p, u, C.POINTER(_Stats)]
    fn.restype = C.c_int
    stats = _Stats()
    status = fn(
        ptx,
        len(ptx),
        bounds.ctypes.data,
        len(a),
        len(b),
        *dims,
        _OPS[op],
        device,
        faces.ctypes.data,
        len(faces),
        C.byref(stats),
    )
    if status:
        raise RuntimeError(stats.error.decode(errors="replace"))
    if not 0 < stats.ntris <= len(faces):
        raise RuntimeError("Invalid CUDA box mesh size")
    vertices, faces = _compact(axes, faces[: stats.ntris])
    info = {
        "operation": op,
        "device": stats.device.decode(errors="replace"),
        "ordinal": stats.ordinal,
        "init_ms": stats.init_ms,
        "compute_ms": stats.compute_ms,
        "copy_ms": stats.copy_ms,
        "boxes": len(bounds),
        "cells": cells,
        "triangles": len(faces),
    }
    return vertices, faces, info
