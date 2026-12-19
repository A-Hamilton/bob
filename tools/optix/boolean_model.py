"""Evaluate solids in Bob and run terminal Boolean operations on CUDA."""

import secrets

import bob_scene
from model_source import _call, _split, statements

_OPS = {"add", "cut", "intersect"}
_SETTINGS = {"camera", "light", "lamp", "sun", "ground", "world", "sky", "render", "settings"}


def _plan(source):
    """Require a terminal operation. No measurement may observe the uncut part."""
    lines = statements(source)
    words = [t[0] for row in lines for t in row]
    if "def" in words or "del" in words:
        return None
    while lines and lines[-1][0][0] in _SETTINGS and _call(lines[-1]):
        lines.pop()
    if not lines:
        return None
    row = lines.pop()
    name = row[0][0]
    if len(row) < 7 or row[1][0] != "=" or name.startswith("_") or words.count(name) != 1:
        return None
    stages = list(_split(row[2:], "|"))
    if not all(stages):
        return None
    matches = [i for i, stage in enumerate(stages) if i and stage[0][0] in _OPS]
    if not matches or matches[-1] - matches[0] + 1 != len(matches):
        return None
    index = matches[0]
    call = stages[index]
    if not _call(call):
        return None
    fields = list(_split(call[2:-1], ","))
    if not fields[-1]:
        fields.pop()
    if (
        not fields
        or not fields[0]
        or len(fields) > 2
        or (len(fields[0]) > 1 and fields[0][1][0] == "=")
    ):
        return None
    tag = "bobGpu" + secrets.token_hex(8)
    tool = fields[0]
    if len(tool) == 1 and tool[0][0].startswith("_") and words.count(tool[0][0]) == 2:
        # An isolated array helper can be sampled once without expanding its copies.
        for prev in lines:
            if len(prev) >= 3 and prev[0][0] == tool[0][0] and prev[1][0] == "=":
                tool = prev[2:]
    prefix = ""
    if tool[0][0] == "array" and _call(tool):
        prefix = (
            f"def {tag}Array(part,n=2,step=(1,0,0))=["
            f'print("{tag}:count",n*1),print("{tag}:step",step*1),part][2];'
        )

    def text(block):
        raw = source[block[0].start() : block[-1].end()]
        if prefix and block[0].start() <= tool[0].start() < block[-1].end():
            start = tool[0].start() - block[0].start()
            raw = raw[:start] + tag + "Array" + raw[start + len("array") :]
        return raw

    prints = []
    required = {"count", "step"} if prefix else set()
    if len(fields) == 2:
        extra = fields[1]
        if len(extra) < 3 or [t[0] for t in extra[:2]] != ["at", "="]:
            return None
        required.add("at")
        prints.append(f'print("{tag}:at",[{tag}P*1 for {tag}P in ({text(extra[2:])})])')
    material = ""
    transforms = []
    tools = [(call[0][0], tag, text(fields[0]))]
    for i in matches[1:]:
        stage = stages[i]
        if not _call(stage):
            return None
        args = stage[2:-1]
        if args and args[-1][0] == ",":
            args = args[:-1]
        if not args or len(list(_split(args, ","))) != 1 or (len(args) > 1 and args[1][0] == "="):
            return None
        tools.append((stage[0][0], f"{tag}Tool{i}", text(args)))
    for stage in stages[matches[-1] + 1 :]:
        if not _call(stage):
            return None
        key = stage[0][0]
        if key == "mat" and stage is stages[-1] and not any(t[0] == "part" for t in stage):
            material = " | " + text(stage)
            continue
        args = stage[2:-1]
        if args and args[-1][0] == ",":
            args = args[:-1]
        if (
            key not in {"align_z0", "scale"}
            or key in transforms
            or len(list(_split(args, ","))) != 1
            or any(t[0] == "=" for t in args)
        ):
            return None
        transforms.append(key)
        required.add(key)
        expr = text(args) if args else ("0" if key == "align_z0" else "1")
        prints.append(f'print("{tag}:{key}",({expr})*1)')
    before = source[: stages[index - 1][-1].end()]
    if prefix and tool[0].start() < len(before):
        before = before[: tool[0].start()] + tag + "Array" + before[tool[0].end() :]
    operands = [f"{key} = {expr}" for _, key, expr in tools]
    rewritten = ";".join([before + material, *operands, *prints])
    steps = [(op, key) for op, key, _ in tools]
    return name, steps, tag, prefix + rewritten + source[row[-1].end() :], transforms, required


def _offsets(values):
    import numpy as np

    def coords(value):
        xyz = np.asarray(value)
        if (
            xyz.dtype.kind not in "uif"
            or xyz.ndim not in (1, 2)
            or xyz.shape[-1] not in (2, 3, 4)
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Expected finite tool positions, e.g. (x,y) or (x,y,z)")
        # Match Bob's to_v3: a missing Z is zero and a fourth component is ignored.
        out = np.zeros((*xyz.shape[:-1], 3), np.float64)
        out[..., : xyz.shape[-1]] = xyz[..., :3]
        return out

    positions = coords(values.get("at", [0, 0, 0])).reshape(-1, 3)
    n = values.get("count", 1)
    if type(n) not in (int, float) or not 1 <= n <= 256:
        raise ValueError("Expected a tool array count from 1 to 256")
    if len(positions) * int(n) > 65536:
        raise ValueError("Too many Boolean tools")
    step = coords(values.get("step", [1, 0, 0]))
    if step.shape != (3,):
        raise ValueError("Expected a three-dimensional array step")
    return (positions[:, None, :] + np.arange(int(n))[:, None] * step).reshape(-1, 3)


def _operand(data, name):
    import numpy as np

    part = data["parts"][name]
    if not part["watertight"] or part["components"] != 1 or part["genus"] != 0:
        raise ValueError("Expected one closed, hole-free solid per operand")
    mid = data["mesh_names"].index(name)
    triangles = data["vertices"].reshape(-1, 3, 3)[data["ids"] == mid]
    bounds = np.array([part["bbox_min"], part["bbox_max"]], dtype=np.float64)
    limits = bounds.astype(np.float32)
    if not (limits[1] > limits[0]).all():
        raise ValueError("Collapsed Boolean bounds")
    # Require identical outlines on both Z planes, convex caps, and vertical walls.
    v = triangles.reshape(-1, 3)
    low = np.unique(v[v[:, 2] == limits[0, 2], :2], axis=0)
    high = np.unique(v[v[:, 2] == limits[1, 2], :2], axis=0)
    if len(low) < 3 or not np.array_equal(low, high) or not np.isin(v[:, 2], limits[:, 2]).all():
        raise ValueError("Expected a vertical prism")
    xy = low.astype(np.float64)
    u = xy - xy.mean(axis=0)
    xy = xy[np.argsort(np.arctan2(u[:, 1], u[:, 0]))]
    edges = np.roll(xy, -1, axis=0) - xy

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    if (cross(edges, np.roll(edges, -1, axis=0)) <= 0).any():
        raise ValueError("Expected a convex prism")
    side = triangles[np.ptp(triangles[:, :, 2], axis=1) > 0, :, :2]
    # Reject twisted walls and non-boundary chords, even with the same caps.
    if len(side) != 2 * len(xy):
        raise ValueError("Expected vertical prism walls")
    _, indices = np.unique(np.vstack([xy, side.reshape(-1, 2)]), axis=0, return_inverse=True)
    order = np.argsort(indices.ravel()[: len(xy)])
    wall = order[indices.ravel()[len(xy) :]].reshape(-1, 3)
    delta = (wall - np.roll(wall, 1, axis=1)) % len(xy)
    if not (np.sort(delta, axis=1) == [0, 1, len(xy) - 1]).all():
        raise ValueError("Non-vertical Boolean tool")
    box = len(xy) == 4 and np.all((xy == limits[0, :2]) | (xy == limits[1, :2]))
    return bounds, xy, box


def _prisms(data, name, tool, op, offsets, device):

    a, outer, base_box = _operand(data, name)
    b, ring, tool_box = _operand(data, tool)
    tools = b + offsets[:, None, :]
    if base_box and tool_box:
        import box_csg

        return box_csg.generate(a[None], tools, op, device)
    if op != "cut" or (tools[:, 0, 2] >= a[0, 2]).any() or (tools[:, 1, 2] <= a[1, 2]).any():
        raise ValueError("Expected two axis-aligned boxes or a through-cut across both Z faces")
    import drill

    center = ring.mean(axis=0)
    return drill.generate(outer, offsets[:, :2] + center, ring - center, a[0, 2], a[1, 2], device)


def _triangles(data, name):
    mid = data["mesh_names"].index(name)
    return data["vertices"].reshape(-1, 3, 3)[data["ids"] == mid]


def _compute(data, name, tool, op, offsets, device):
    import numpy as np

    try:
        return _prisms(data, name, tool, op, offsets, device)
    except ValueError:
        # Other operands need triangle/triangle crossings, including partial
        # depth cuts, nonconvex parts and surfaces of arbitrary genus.
        pass
    import mesh_csg

    a, b = _triangles(data, name), _triangles(data, tool)
    if len(offsets) > 1:
        if len(offsets) > 256 or len(b) * len(offsets) + len(a) > mesh_csg._MAX_FACES:
            raise ValueError("Too many Boolean mesh copies")
        extent = np.ptp(b.reshape(-1, 3).astype(np.float64), axis=0)
        for i, offset in enumerate(offsets):
            if (np.abs(offsets[:i] - offset) <= extent).all(axis=1).any():
                raise ValueError("Expected separate bounding boxes for repeated Boolean tools")
    if offsets.any() or len(offsets) != 1:
        b = (b + offsets[:, None, None, :]).reshape(-1, 3, 3)
    return mesh_csg.generate(a, b, op, device)


def _shade(vertices, faces):
    """Emit split flat normals, including the inward-facing walls of holes."""
    import numpy as np

    xyz = vertices.astype(np.float32)
    pos = xyz[faces]
    normals = np.empty_like(pos)
    for start in range(0, len(faces), 65536):
        chunk = slice(start, start + 65536)
        a, b, c = pos[chunk].astype(np.float64).transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n, axis=1)
        if np.any(length == 0) or not np.isfinite(length).all():
            raise ValueError("Collapsed Boolean triangle at mesh precision")
        normals[chunk] = (n / length[:, None])[:, None]
    return pos.reshape(-1, 3), normals.reshape(-1, 3)


def model(source, path, device, *, export=False, **kwargs):
    plan = _plan(source)
    if plan is None:
        return None
    name, steps, tag, rewritten, transforms, required = plan
    log = []
    data = bob_scene.read_scene(path, source=rewritten, log=log, **kwargs)
    expected = [name, *(key for _, key in steps)]
    if sorted(data["mesh_names"]) != sorted(expected) or set(data["parts"]) != set(expected):
        raise ValueError("CUDA Booleans require one visible part and one material per operand")
    values = bob_scene.probe_values(log, tag)
    if set(values) != required:
        raise ValueError("Bob could not supply all Boolean parameters")
    offsets = _offsets(values)
    op, _ = steps[0]
    vertices, faces, info = _compute(data, name, tag, op, offsets, device)
    info.update(operation=op, tools=len(offsets), triangles=len(faces))
    if len(steps) > 1:
        import mesh_csg

        reports = [info]
        for op, key in steps[1:]:
            vertices, faces, info = mesh_csg.generate(
                vertices[faces], _triangles(data, key), op, device
            )
            info.update(operation=op, tools=1, triangles=len(faces))
            reports.append(info)
        info = {
            "method": "mesh",
            "operation": " | ".join(op for op, _ in steps),
            "operations": [op for op, _ in steps],
            "steps": reports,
            "compute_ms": sum(step["compute_ms"] for step in reports),
            "triangles": len(faces),
            "device": info["device"],
            "ordinal": info["ordinal"],
        }
    if any(step.get("assembly") == "CPU" for step in info.get("steps", [info])):
        data["warnings"].append(
            "Complex face loops required CPU assembly. CUDA validated the output mesh."
        )
    return _finish(data, name, vertices, faces, info, values, transforms, export)


def _finish(data, name, vertices, faces, info, values, transforms, export):
    import numpy as np

    for key in transforms:
        amount = values.get(key)
        if type(amount) not in (int, float) or not np.isfinite(amount):
            raise ValueError("Expected a finite numeric transform")
        if key == "align_z0":
            vertices[:, 2] += amount - vertices[:, 2].min()
        elif amount > 0:
            vertices *= amount
        else:
            raise ValueError("Expected positive uniform scale")
    if not np.isfinite(vertices).all() or np.max(np.abs(vertices)) > np.finfo("f").max:
        raise ValueError("Boolean result exceeds float32 range")
    if (transforms or info.get("method") != "mesh") and len(
        np.unique(vertices.astype(np.float32), axis=0)
    ) != len(vertices):
        raise ValueError("Boolean vertices coincide at mesh precision")
    if transforms and info.get("method") == "mesh":
        # Applying a transform after clipping introduces a second float32
        # rounding. Check it before either renderer or exporter sees the mesh.
        rounded = vertices.astype(np.float32).astype(np.float64)
        for start in range(0, len(faces), 65536):
            chunk = faces[start : start + 65536]
            a, b, c = vertices[chunk].transpose(1, 0, 2)
            x, y, z = rounded[chunk].transpose(1, 0, 2)
            if (np.sum(np.cross(b - a, c - a) * np.cross(y - x, z - x), axis=1) <= 0).any():
                raise ValueError("Boolean transform collapses or reverses a triangle")
        vertices = rounded

    material = data["materials"][data["mesh_names"].index(name)]
    part = {
        "verts": len(vertices),
        "faces": len(faces),
        "tris": len(faces),
        "bbox_min": vertices.min(axis=0).tolist(),
        "bbox_max": vertices.max(axis=0).tolist(),
    }
    points, directions = (None, None) if export else _shade(vertices, faces)
    data.update(
        vertices=points,
        normals=directions,
        ids=np.zeros(len(faces), np.uint32),
        materials=[material],
        mesh_names=[name],
        parts={name: part},
    )
    if not export:
        data["warnings"].append("CUDA Boolean surfaces use flat triangle normals.")
    return data, vertices, faces, info
