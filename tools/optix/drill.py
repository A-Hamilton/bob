"""CUDA through-cuts on a rectangular grid, with optional rounded plate corners."""

import ctypes as C

import numpy as np

from gpu_runtime import load_gpu


def _polygon(points, name):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or not 3 <= len(p) <= 4096 or not np.isfinite(p).all():
        raise ValueError(f"Invalid {name} polygon")
    # Canonicalize the start for the polar-angle merge in drill_caps. Check
    # the complete turn as well as each vertex to exclude self-crossing stars.
    p = np.roll(p, -np.lexsort((p[:, 0], p[:, 1]))[0], axis=0)
    e = np.roll(p, -1, axis=0) - p
    f = np.roll(e, -1, axis=0)
    angles = np.arctan2(e[:, 1], e[:, 0]) % (2 * np.pi)
    if (e[:, 0] * f[:, 1] <= e[:, 1] * f[:, 0]).any() or (np.diff(angles) <= 0).any():
        raise ValueError(f"Expected a strictly convex CCW {name} polygon")
    return p


def _grid(centers, ring, outline):
    c = np.asarray(centers, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 2 or not 1 <= len(c) <= 262144 or not np.isfinite(c).all():
        raise ValueError("Invalid drill centers")
    x, y = (np.unique(axis) for axis in c.T)
    if len(x) * len(y) != len(c) or len(np.unique(c, axis=0)) != len(c):
        raise ValueError("Expected a Cartesian grid with no duplicate or missing holes")
    c = c[np.lexsort((c[:, 0], c[:, 1]))]
    eps = 32 * np.finfo(float).eps * max(np.abs(c).max(), np.abs(outline).max())
    seams = []
    for axis, values in enumerate((x, y)):
        lo, hi = outline[:, axis].min(), outline[:, axis].max()
        if len(values) > 2 and not np.allclose(
            np.diff(values), values[1] - values[0], rtol=1e-5, atol=eps
        ):
            raise ValueError("Expected a regular grid of drill centers")
        bounds = np.r_[lo, (values[1:] + values[:-1]) * 0.5, hi]
        if (values + ring[:, axis].min() <= bounds[:-1] + eps).any() or (
            values + ring[:, axis].max() >= bounds[1:] - eps
        ).any():
            raise ValueError("Drill holes touch or cross a cell or plate edge")
        seams.append(bounds)
    return c, seams[0], seams[1], eps


def _layout(outline, centers, ring):
    p, r = _polygon(outline, "plate"), _polygon(ring, "cutter")
    normals = np.roll(r, -1, axis=0) - r
    if (normals[:, 1] * r[:, 0] <= normals[:, 0] * r[:, 1]).any():
        raise ValueError("The cutter must surround the origin")
    c, x, y, eps = _grid(centers, r, p)
    if np.linalg.norm(normals, axis=1).min() <= eps:
        raise ValueError("Cutter edges are too small at the supplied coordinates")
    nx, ny = len(x) - 1, len(y) - 1
    if 2 * len(c) * len(r) + 4 * len(c) + 2 * (nx + ny + len(p) - 4) > (1 << 22):
        raise ValueError("Drill mesh exceeds 8 Mi triangles")

    # Split only the four long, axis-aligned sides at row and column seams.
    # Any bevel arc must be wholly contained in its corresponding corner cell.
    sides = []
    for coord, value in (
        (p[:, 1], y[0]),
        (p[:, 0], x[-1]),
        (p[:, 1], y[-1]),
        (p[:, 0], x[0]),
    ):
        hit = coord == value
        start = np.flatnonzero(hit & np.roll(hit, -1))
        if len(start) != 1:
            raise ValueError("Expected four axis-aligned sides on the plate")
        sides.append(start[0])

    nodes = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    grid = np.arange(len(nodes), dtype=np.uint32).reshape(ny + 1, nx + 1)
    origin = grid[:-1, :-1].ravel()
    cells = (origin[:, None] + np.array([0, 1, nx + 2, nx + 1], np.uint32)).ravel()
    boundary = np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))
    chains = {}
    for k, (i, j) in enumerate(((0, 0), (-1, 0), (-1, -1), (0, -1))):
        chain = p[np.arange(sides[k - 1] + 1, sides[k] + 1 + (len(p) if not k else 0)) % len(p)]
        if (
            not len(chain)
            or (nx > 1 and (chain[:, 0] >= x[1] if i == 0 else chain[:, 0] <= x[-2]).any())
            or (ny > 1 and (chain[:, 1] >= y[1] if j == 0 else chain[:, 1] <= y[-2]).any())
        ):
            raise ValueError("Plate corner crosses a drill grid seam")
        # Test all cutter points against the clipped corner, including cases
        # with just one row or column where several arcs share the same cell.
        if len(chain) > 1:
            d = np.diff(chain, axis=0)
            inward = np.column_stack((-d[:, 1], d[:, 0]))
            hole = c.reshape(ny, nx, 2)[j, i] + r
            clearance = (hole @ inward.T).min(axis=0) - (chain[:-1] * inward).sum(axis=1)
            if (clearance <= eps * np.linalg.norm(inward, axis=1)).any():
                raise ValueError("Drill hole touches or crosses a rounded corner")
        corner = grid[j, i]
        nodes[corner] = chain[0]
        chains[corner] = np.r_[
            corner, np.arange(len(nodes), len(nodes) + len(chain) - 1, dtype=np.uint32)
        ]
        nodes = np.vstack((nodes, chain[1:]))

    def insert_corners(ids):
        sizes = np.ones(len(ids), dtype=np.uint32)
        for corner, chain in chains.items():
            sizes[ids == corner] = len(chain)
        offsets = np.empty(len(ids) + 1, np.uint32)
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])
        out = np.empty(offsets[-1], np.uint32)
        out[offsets[:-1]] = ids
        for corner, chain in chains.items():
            start = offsets[np.flatnonzero(ids == corner)[0]]
            out[start : start + len(chain)] = chain
        return out, offsets

    cells, offsets = insert_corners(cells)
    boundary, _ = insert_corners(boundary)
    # Only the southwest cell may begin partway around its corner arc.
    first = cells[: offsets[4]]
    first[:] = np.roll(first, 1 - len(chains[grid[0, 0]]))
    plan = np.concatenate((offsets[::4], cells, boundary))
    xy = np.vstack((nodes, c, r))
    return xy, plan, (len(nodes), len(c), len(r), len(cells), len(boundary))


class _Stats(C.Structure):
    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        ("init_ms", C.c_float),
        ("compute_ms", C.c_float),
        ("copy_ms", C.c_float),
        ("ordinal", C.c_uint),
    ]


def generate(outline, centers, ring, zmin, zmax, device):
    """Return an indexed, outward-wound solid with polygonal vertical bores."""
    if type(device) is not int or not 0 <= device <= 0x7FFFFFFF:
        raise ValueError("Invalid CUDA device ordinal")
    if not np.isfinite([zmin, zmax]).all() or zmin >= zmax:
        raise ValueError("Expected a positive plate thickness")
    xy, plan, sizes = _layout(outline, centers, ring)
    nodes, count, sides, loops, perimeter = sizes
    lib, ptx = load_gpu("drill.ptx")
    fn = lib.bob_cuda_drill_v1
    p, u, d = C.c_void_p, C.c_uint, C.c_double
    fn.argtypes = [C.c_char_p, u, p, u, u, u, p, u, u, d, d, u, p, p, C.POINTER(_Stats)]
    fn.restype = C.c_int
    v = np.empty((2 * (nodes + count * sides), 3), np.float64)
    f = np.empty((2 * (loops + 2 * count * sides + perimeter), 3), np.uint32)
    stats = _Stats()
    if fn(
        ptx,
        len(ptx),
        xy.ctypes.data,
        nodes,
        count,
        sides,
        plan.ctypes.data,
        loops,
        perimeter,
        zmin,
        zmax,
        device,
        v.ctypes.data,
        f.ctypes.data,
        C.byref(stats),
    ):
        raise RuntimeError(stats.error.decode(errors="replace"))
    if not np.isfinite(v).all() or f.max() >= len(v):
        raise RuntimeError("Invalid CUDA drill mesh")
    info = {k: getattr(stats, k) for k in ("ordinal", "init_ms", "compute_ms", "copy_ms")}
    info.update(
        operation="cut",
        holes=count,
        triangles=len(f),
        device=stats.device.decode(errors="replace"),
    )
    return v, f, info
