"""Offload independent terrain solids while Bob evaluates the rest of the scene."""

import ctypes as C
import math
import re

import numpy as np

import bob_scene
from gpu_runtime import load_gpu
from model_source import statements


class _Stats(C.Structure):
    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        *((k, C.c_float) for k in ("init_ms", "compute_ms", "copy_ms")),
        *((k, C.c_uint) for k in ("ordinal", "nverts", "ntris")),
    ]


def _fields(tokens):
    """Split an argument list at the outermost commas."""
    depth = start = 0
    for i, t in enumerate(tokens):
        if t[0] in ("(", "[", "{"):
            depth += 1
        elif t[0] in (")", "]", "}"):
            depth -= 1
        elif t[0] == "," and not depth:
            yield tokens[start:i]
            start = i + 1
    if start < len(tokens):
        yield tokens[start:]


def _number(tokens):
    if len(tokens) == 1:
        word = tokens[0][0]
        if word in ("true", "True", "false", "False"):
            return float(word.lower() == "true")
        if word[0] in "0123456789.":
            return float(word)
    if len(tokens) == 2 and tokens[0][0] in ("+", "-"):
        return _number(tokens[1:]) * (-1 if tokens[0][0] == "-" else 1)
    raise ValueError("Expected a numeric literal")


def _plan(source):
    """Recognize one named terrain with literal arguments and an optional material.

    Never feed the low resolution stand-in into a user function, another
    modeling operation, a measurement, or a computed setting.
    """
    if "terrain" not in source:
        return None
    lines = statements(source)
    matches = [line for line in lines if [t[0] for t in line[1:4]] == ["=", "terrain", "("]]
    if len(matches) != 1:
        return None
    line = matches[0]
    name = line[0][0]
    if not re.fullmatch(r"[A-Za-z]\w*", name, re.ASCII):
        return None
    all_words = [t[0] for row in lines for t in row]
    if all_words.count(name) != 1 or all_words.count("terrain") != 1:
        return None
    if (
        "def" in all_words
        or "del" in all_words
        or any(row[0][0] in ("true", "True", "false", "False") for row in lines)
    ):
        return None
    depth = 0
    for i in range(3, len(line)):
        word = line[i][0]
        depth += (word == "(") - (word == ")")
        if not depth:
            break
    tail = [t[0] for t in line[i + 1 :]]
    if tail:
        if tail[:3] not in (["|", "mat", "("], ["|", "material", "("]) or tail[-1] != ")":
            return None
        # A keyword named part would override the piped mesh in Bob.
        depth = 1
        for word in tail[3:-1]:
            depth += (word == "(") - (word == ")")
            if not depth or word in ("part", "|"):
                return None

    values = {}
    positional = ("sx", "sy", "height")
    keywords = {"res", "octaves", "seed", "ridged", "falloff", "scale", "flat"}
    start = end = line[i].start()
    replacement = "res=2" if line[i - 1][0] in ("(", ",") else ",res=2"
    named = False
    for j, field in enumerate(_fields(line[4:i])):
        if len(field) >= 2 and field[1][0] == "=":
            key, field = field[0][0], field[2:]
            named = True
        elif not named and j < len(positional):
            key = positional[j]
        else:
            return None
        if key in values or (key not in positional and key not in keywords):
            return None
        try:
            if key == "flat":
                if (
                    len(field) < 7
                    or field[0][0] not in ("(", "[")
                    or field[-1][0] not in (")", "]")
                ):
                    return None
                values[key] = tuple(_number(x) for x in _fields(field[1:-1]))
                if len(values[key]) != 3:
                    return None
            else:
                values[key] = _number(field)
        except ValueError:
            return None
        if key == "res":
            start, end, replacement = field[0].start(), field[-1].end(), "2"

    sx = values.get("sx", 10.0)
    sy = values.get("sy", sx)
    height = values.get("height", sx * 0.2)
    res = values.get("res", 128)
    octaves = values.get("octaves", 6)
    args = np.array(
        [
            sx,
            sy,
            height,
            values.get("seed", 0),
            values.get("ridged", 0),
            values.get("falloff", 0),
            values.get("scale", 0),
            *values.get("flat", (0, 0, 0)),
        ],
        dtype=np.float64,
    )
    if not np.isfinite(args).all() or not math.isfinite(octaves):
        raise ValueError("Expected finite terrain arguments")
    if min(sx, sy, height) <= 0 or not 2 <= res <= 2048:
        raise ValueError("terrain: sizes and height must be positive, res 2..2048")
    if not math.isfinite(int(res) * max(sx, sy)):
        raise ValueError("Terrain dimensions overflow the grid calculation")
    # Bob truncates resolution before rounding each axis, with ties rounded up.
    nx, ny = (max(2, int(int(res) * side / max(sx, sy) + 0.5)) for side in (sx, sy))
    rewritten = source[:start] + replacement + source[end:]
    return name, rewritten, args, nx, ny, max(1, min(12, int(octaves)))


def _generate(args, nx, ny, octaves, device):
    if not 0 <= device <= 0x7FFFFFFF:
        raise ValueError("Invalid CUDA device ordinal")
    lib, ptx = load_gpu("terrain.ptx")
    fn = lib.bob_cuda_terrain_v1
    p, u = C.c_void_p, C.c_uint
    fn.argtypes = [C.c_char_p, u, p, u, u, u, u, p, p, C.POINTER(_Stats)]
    fn.restype = C.c_int
    w = nx + 3
    vertices = np.empty((w * (ny + 1) + w * ny + 2, 3), np.float64)
    faces = np.empty((4 * w * ny + 2 * w, 3), np.uint32)
    stats = _Stats()
    status = fn(
        ptx,
        len(ptx),
        args.ctypes.data,
        nx,
        ny,
        octaves,
        device,
        vertices.ctypes.data,
        faces.ctypes.data,
        C.byref(stats),
    )
    if status:
        raise RuntimeError(stats.error.decode(errors="replace"))
    if not w * (ny + 1) <= stats.nverts <= len(vertices) or not 0 < stats.ntris <= len(faces):
        raise RuntimeError("Invalid CUDA terrain output lengths")
    vertices, faces = vertices[: stats.nverts], faces[: stats.ntris]
    if faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        raise RuntimeError("Invalid CUDA terrain mesh")
    info = {
        "device": stats.device.decode(errors="replace"),
        "ordinal": stats.ordinal,
        "init_ms": stats.init_ms,
        "compute_ms": stats.compute_ms,
        "copy_ms": stats.copy_ms,
    }
    return vertices, faces, info


def _shade(vertices, faces):
    """Approximate Bob's 70-degree smoothing with area-weighted top normals.

    Preserve the hard seams at every wall and the base. Chunk scratch arrays
    so a large field needs only the output buffers and one normal per vertex.
    """
    xyz = vertices.astype(np.float32)
    pos = xyz[faces]
    normals = np.empty_like(pos)
    sums = np.zeros_like(xyz)
    batches = range(0, len(faces), 131072)
    for start in batches:
        batch = slice(start, start + 131072)
        a, b, c = pos[batch].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        top = n[:, 2] > 0
        # Scatter one component at a time. Keep corner order and repeated vertices.
        rows = slice(None) if top.all() else np.flatnonzero(top)
        up = n[rows]
        for j in range(3):
            idx = faces[batch, j][rows].astype(np.intp, copy=False)
            for k in range(3):
                np.add.at(sums[:, k], idx, up[:, k])
        del rows, up, idx  # Drop scratch arrays before normalizing the batch.
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        normals[batch] = n[:, None]
    sums /= np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-30)
    threshold = math.cos(math.radians(70))
    for start in batches:
        batch = slice(start, start + 131072)
        n = normals[batch]
        smooth = sums[faces[batch]]
        keep = (n[:, :, 2] > 0) & (np.einsum("ijk,ijk->ij", n, smooth) >= threshold)
        np.copyto(n, smooth, where=keep[:, :, None])
    return pos.reshape(-1, 3), normals.reshape(-1, 3)


def model(source, path, device, *, export=False, **kwargs):
    """Return the scene, indexed terrain, and diagnostics, or None if unsupported.

    For STL/OBJ export the caller only needs the indexed buffers and metadata.
    """
    plan = _plan(source)
    if plan is None:
        return None
    name, rewritten, args, nx, ny, octaves = plan
    data = bob_scene.read_scene(path, source=rewritten, **kwargs)
    if data["mesh_names"].count(name) != 1:
        return None
    mid = data["mesh_names"].index(name)
    rows = np.flatnonzero(data["ids"] == mid)
    if not len(rows) or rows[-1] - rows[0] + 1 != len(rows):
        return None
    vertices, faces, info = _generate(args, nx, ny, octaves, device)
    info.update(operation="terrain", name=name, nx=nx, ny=ny, triangles=len(faces))
    part = data["parts"][name]
    part.pop("surface_area", None)
    part.pop("volume", None)
    part.update(
        verts=(nx + 3) * (ny + 1),
        faces=(nx + 3) * ny + 2,
        tris=len(faces),
        bbox_min=vertices.min(axis=0).tolist(),
        bbox_max=vertices.max(axis=0).tolist(),
    )
    start, end = rows[0], rows[-1] + 1

    def replace(key, new, stride):
        old = data[key]
        if start or end < len(data["ids"]):
            new = np.concatenate((old[: start * stride], new, old[end * stride :]))
        data[key] = new

    if export:
        pos = normals = np.empty((0, 3), np.float32)
    else:
        pos, normals = _shade(vertices, faces)
    replace("vertices", pos, 3)
    replace("normals", normals, 3)
    replace("ids", np.full(len(pos) // 3, mid, np.uint32), 1)
    return data, vertices, faces, info
