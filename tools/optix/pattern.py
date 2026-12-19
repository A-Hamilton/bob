"""CUDA expansion of a single solid ending in a disjoint Bob array or radial."""

import ctypes as C
import secrets

import numpy as np

import bob_scene
from gpu_runtime import load_gpu
from model_source import statements

_SETTINGS = {"camera", "light", "lamp", "sun", "ground", "world", "sky", "render", "settings"}
_PARAMS = {"array": ("n=2", "step=(1,0,0)"), "radial": ("n=6", "r=0", 'axis="z"')}


def _candidate(source):
    """Find a terminal operation. Later settings must not depend on its result."""
    lines = statements(source)
    declared = {line[1][0] for line in lines if len(line) > 1 and line[0][0] == "def"}
    tail = set()
    for line in reversed(lines):
        words = [t[0] for t in line]
        name = words[0]
        if name in _SETTINGS and words[1:2] == ["("] and words[-1] == ")":
            tail.update(words)
            continue
        if (
            len(words) < 5
            or words[1] != "="
            or name.startswith("_")
            or name in tail
            or declared.intersection(tail | {"render"})
        ):
            return None
        # Walk back over the last call's arguments, never into a nested pipe.
        end = len(words)
        if words[-1] == ")":
            depth = 1
            end -= 1
            while depth and end:
                end -= 1
                depth += (words[end] == ")") - (words[end] == "(")
        if end < 5 or words[end - 2] != "|":
            return None
        op = words[end - 1]
        if op in _PARAMS and op not in declared:
            return name, op, line[end - 1]
        return None
    return None


def _source_mesh(path, source, op, token, kwargs):
    # Replace only the last operation with a function returning its input.
    # Bob evaluates the original arguments including names, defaults and time.
    # The reader already captures ignored render keywords. Remove our keys
    # before exposing the original render settings to the caller.
    probe = "_pattern" + secrets.token_hex(8)
    params = _PARAMS[op]
    keys = [p.split("=")[0] for p in params]
    # Bob prints strings without quotes. Require numeric arithmetic in Bob so
    # a string like "3" cannot become a valid count in the JSON probe.
    args = ",".join(f"{probe}_{key}={key}" + ("" if key == "axis" else "*1") for key in keys)
    identity = f"def {probe}(part,{','.join(params)})=[render({args}),part][1];"
    script = identity + source[: token.start()] + probe + source[token.end() :]
    data = bob_scene.read_scene(path, source=script, **kwargs)
    try:
        return data, {key: data["render"].pop(f"{probe}_{key}") for key in keys}
    except KeyError as exc:
        raise ValueError("Bob could not supply the pattern parameters") from exc


def _transforms(op, params):
    # See src/ops.rt. Bob translates first, then rotates around the origin.
    n = params["n"]
    if type(n) not in (int, float) or not 1 <= n <= 256:
        raise ValueError("Pattern count must be from 1 to 256")
    # As in copies_of in src/lang.rt, check the range before truncating.
    n = int(n)
    matrices = np.tile(np.eye(3, 4), (n, 1, 1))
    rotation, offset = matrices[:, :, :3], matrices[:, :, 3]
    if op == "array":
        step = params["step"]
        if (
            not isinstance(step, list)
            or len(step) != 3
            or any(type(x) not in (int, float) for x in step)
        ):
            raise ValueError("Expected an array step of (x,y,z)")
        offset[:] = np.arange(n)[:, None] * np.asarray(step, dtype=float)
    else:
        axis, r = str(params["axis"]).lower(), params["r"]
        if axis not in ("x", "y", "z") or type(r) not in (int, float):
            raise ValueError("Expected radial axis x, y or z and a numeric radius")
        k = "xyz".index(axis)
        a, b = (k + 1) % 3, (k + 2) % 3
        theta = np.arange(n) * (2 * np.pi) / n
        rotation[:, a, a] = rotation[:, b, b] = np.cos(theta)
        rotation[:, b, a] = np.sin(theta)
        rotation[:, a, b] = -rotation[:, b, a]
        offset[:] = rotation[:, :, 1 if k == 0 else 0] * r
    if not np.isfinite(matrices).all() or np.abs(offset).max() > np.finfo("f").max:
        raise ValueError("Pattern transform exceeds float32 range")
    return matrices


def _disjoint(lo, hi):
    # Require a strict gap on some axis for every pair, even after allowing
    # for float32 rounding of the GLB input and CUDA output.
    gap = 8 * np.finfo("f").eps * np.maximum(np.abs(lo), np.abs(hi)).max(axis=0)
    separated = (hi[:, None, :] + gap < lo[None, :, :]).any(axis=2)
    if not (separated | separated.T | np.eye(len(lo), dtype=bool)).all():
        raise ValueError("Pattern bounds touch or overlap. Use CPU Bob for Boolean union.")


class _Stats(C.Structure):
    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        ("init_ms", C.c_float),
        ("compute_ms", C.c_float),
        ("copy_ms", C.c_float),
        ("ordinal", C.c_uint),
    ]


def _expand(vertices, normals, transforms, device):
    lib, ptx = load_gpu("pattern.ptx")
    func = lib.bob_cuda_pattern_v1
    p, u = C.c_void_p, C.c_uint
    func.argtypes = [C.c_char_p, u, p, p, u, p, u, u, p, p, C.POINTER(_Stats)]
    func.restype = C.c_int
    out = np.empty((len(vertices) * len(transforms), 3), np.float32)
    directions = np.empty_like(out)
    stats = _Stats()
    if func(
        ptx,
        len(ptx),
        vertices.ctypes.data,
        normals.ctypes.data,
        len(vertices),
        transforms.ctypes.data,
        len(transforms),
        device,
        out.ctypes.data,
        directions.ctypes.data,
        C.byref(stats),
    ):
        raise RuntimeError(stats.error.decode("utf-8", errors="replace"))
    info = {k: getattr(stats, k) for k in ("ordinal", "init_ms", "compute_ms", "copy_ms")}
    info["device"] = stats.device.decode("utf-8", errors="replace")
    return out, directions, info


def model(source, path, device, *, export=False, **kwargs):
    candidate = _candidate(source)
    if not candidate:
        return None
    if type(device) is not int or not 0 <= device <= 0x7FFFFFFF:
        raise ValueError("Invalid CUDA device ordinal")
    name, op, token = candidate
    data, params = _source_mesh(path, source, op, token, kwargs)
    if list(data["parts"]) != [name] or data["mesh_names"] != [name]:
        raise ValueError("CUDA patterns require a single visible part and a single material")
    part = data["parts"][name]
    if not part["watertight"]:
        raise ValueError("CUDA patterns require a watertight input solid")
    v, normals = data["vertices"], data["normals"]
    for buffer in (v, normals):
        if (
            buffer.shape != (3 * len(data["ids"]), 3)
            or buffer.dtype != np.float32
            or not buffer.flags.c_contiguous
        ):
            raise ValueError("Expected packed Bob float32 triangle buffers")
    transforms = _transforms(op, params)
    count = len(transforms)
    if len(v) * count > 3 * (1 << 23):
        raise ValueError("Pattern exceeds 8 Mi triangles")

    # Transform the source box conservatively before allocating any GPU memory.
    lo = np.minimum(part["bbox_min"], v.min(axis=0))
    hi = np.maximum(part["bbox_max"], v.max(axis=0))
    rot = transforms[:, :, :3]
    center = rot @ ((hi + lo) / 2) + transforms[:, :, 3]
    radius = np.abs(rot) @ ((hi - lo) / 2)
    if (np.abs(center) + radius > np.finfo("f").max).any():
        raise ValueError("Pattern bounds exceed float32 range")
    _disjoint(center - radius, center + radius)

    points, directions, info = _expand(v, normals, transforms, device)
    copies = points.reshape(count, -1, 3)
    lo, hi = copies.min(axis=1), copies.max(axis=1)
    if not np.isfinite([lo, hi]).all() or not np.isfinite(directions).all() or (lo >= hi).any():
        raise ValueError("Invalid or collapsed CUDA pattern geometry")
    _disjoint(lo, hi)
    ids = np.tile(data["ids"], count)
    data.update(vertices=points, normals=directions, ids=ids)
    for key in ("verts", "faces", "tris", "components", "genus", "volume", "surface_area"):
        part[key] *= count
    part.update(bbox_min=lo.min(axis=0).tolist(), bbox_max=hi.max(axis=0).tolist())
    info.update(operation=op, copies=count, triangles=len(ids))

    if export:
        # Index each source position once. Split corner normals stay in the
        # render buffers, while adjacent OBJ faces share the same vertices.
        _, first, index = np.unique(v, axis=0, return_index=True, return_inverse=True)
        vertices = copies[:, first].reshape(-1, 3)
        offsets = np.arange(count, dtype=np.uint32)[:, None] * len(first)
        indices = offsets + index.ravel().astype(np.uint32)
    else:
        vertices = points
        indices = np.arange(len(points), dtype=np.uint32)
    return data, vertices, indices.reshape(-1, 3), info
