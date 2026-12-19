"""Lower two supported chains of curved Booleans to CUDA parameter lists.

Keep expressions in Bob. The scene reader evaluates a cheap stand-in with the
original material and camera. No result or intermediate used elsewhere can
be replaced by the stand-in.
"""

import secrets

from model_source import _call, _split, statements

_SETTINGS = {"camera", "light", "lamp", "sun", "ground", "world", "sky", "render", "settings"}


class _Unsupported(Exception):
    pass


def _require(test):
    if not test:
        raise _Unsupported


def _arguments(tokens, name, positional, keywords=()):

    _require(tokens and tokens[0][0] == name and _call(tokens))
    args = list(_split(tokens[2:-1], ","))
    if not args[-1]:
        args.pop()
    _require(len(args) == positional + len(keywords) and all(args))
    named = {}
    for arg in args[:positional]:
        _require(len(arg) < 2 or arg[1][0] != "=")
    for arg in args[positional:]:
        _require(len(arg) > 2 and arg[1][0] == "=")
        named[arg[0][0]] = arg[2:]
    _require(set(named) == set(keywords))
    return args[:positional] + [named[k] for k in keywords]


def _plan(source):

    rows = statements(source)
    words = [t[0] for row in rows for t in row]
    _require("def" not in words and "del" not in words)
    while rows and rows[-1][0][0] in _SETTINGS and _call(rows[-1]):
        rows.pop()
    _require(rows)
    row = rows.pop()
    name = row[0][0]
    _require(
        len(row) > 3 and row[1][0] == "=" and not name.startswith("_") and words.count(name) == 1
    )
    chain = list(_split(row[2:], "|"))
    _require(4 <= len(chain) <= 7 and all(chain))
    base = chain[0]
    add, cut, last = (
        _arguments(op, key, 1)[0] for op, key in zip(chain[1:4], ("add", "cut", "cut"))
    )

    tag = "curve" + secrets.token_hex(8)
    edits = []
    keys = []

    def text(tokens):
        return source[tokens[0].start() : tokens[-1].end()]

    def capture(key, args):
        keys.append(key)
        expressions = ",".join(f"({text(a)})*1" for a in args)
        return f'print("{tag}:{key}",[{expressions}])'

    def symbol(key, tokens):
        keys.append(key)
        return f'print("{tag}:{key}",{text(tokens)})'

    if add[0][0] == "radial":
        kind = "gear"
        helper, count = _arguments(add, "radial", 2)
        ident = helper[0][0]
        _require(len(helper) == 1 and ident.startswith("_") and words.count(ident) == 2)
        definitions = [r for r in rows if len(r) > 2 and r[0][0] == ident and r[1][0] == "="]
        _require(len(definitions) == 1)
        definition = definitions[0]
        tooth = list(_split(definition[2:], "|"))
        _require(len(tooth) == 2)
        shape = _arguments(tooth[0], "box", 3, ["at"])
        style, width, segs = _arguments(tooth[1], "bevel", 2, ["segs"])
        sample = [capture("tooth", shape + [width, segs]), symbol("style", style)]
        edits.append((definition[0].start(), definition[-1].end(), ";".join(sample)))
        probes = [
            capture("root", _arguments(base, "cyl", 2, ["segs"]) + [count]),
            capture("bore", _arguments(cut, "cyl", 2, ["segs"])),
            capture("cone", _arguments(last, "cone", 3, ["segs", "z0"])),
        ]
    else:
        kind = "tee"
        probes = []
        for key, call in (("outer", base), ("inner", cut)):
            radius, length, segs, axis = _arguments(call, "cyl", 2, ["segs", "axis"])
            probes.extend([capture(key, [radius, length, segs]), symbol(key + "Axis", axis)])
        probes.extend(
            [
                capture("branch", _arguments(add, "cyl", 2, ["segs", "z0"])),
                capture("passage", _arguments(last, "cyl", 2, ["segs", "z0"])),
            ]
        )
    transforms = []
    material = ""
    for op in chain[4:]:
        key = op[0][0]
        if key == "mat" and op is chain[-1]:
            _require(_call(op) and all(t[0] != "part" for t in op))
            material = " | " + text(op)
        else:
            _require(key in ("align_z0", "scale") and key not in transforms)
            probes.append(capture(key, _arguments(op, key, 1)))
            transforms.append(key)
    probes.append(f"{name}=box(1,1,1)" + material)
    edits.append((row[0].start(), row[-1].end(), ";".join(probes)))
    for start, end, body in reversed(edits):
        source = source[:start] + body + source[end:]
    return kind, name, tag, source, set(keys), transforms


def plan(source):
    try:
        return _plan(source)
    except _Unsupported:
        return None


def parameters(kind, values):
    if kind == "tee":
        outer, length, n = values["outer"]
        inner, run, m = values["inner"]
        branch, height, p, z = values["branch"]
        passage, rise, q, z2 = values["passage"]
        if not (
            values["outerAxis"] == values["innerAxis"] == "x"
            and n == m == p == q
            and z == z2 == 0
            and run > length
            and rise > height
        ):
            raise ValueError("Expected equal segments, perpendicular cylinders and through bores")
        return [outer, length, branch, height, inner, passage, n]
    r, h, n, teeth = values["root"]
    dx, dy, depth, offset, w, segs = values["tooth"]
    bore, reach, m = values["bore"]
    low, high, height, k, z = values["cone"]
    if not (
        values["style"] == "vertical"
        and depth == h
        and reach > h
        and m == k
        and isinstance(offset, list)
        and len(offset) == 3
        and offset[1:] == [0, 0]
        and 1 <= segs <= 64
    ):
        raise ValueError("Expected centered full-height teeth and a coaxial through bore")
    return [r, h, n, teeth, dx, dy, offset[0], w, segs, bore, m, low, high, height, z]


def model(source, path, device, *, export=False, **kwargs):
    request = plan(source)
    if request is None:
        return None
    import bob_scene
    import curve

    kind, name, tag, script, keys, transforms = request
    log = []
    data = bob_scene.read_scene(path, source=script, log=log, **kwargs)
    values = bob_scene.probe_values(log, tag)
    if data["mesh_names"] != [name] or set(values) != keys:
        raise ValueError("Expected one part and a complete set of curved Boolean parameters")
    from boolean_model import _finish

    params = parameters(kind, values)
    for key in transforms:
        values[key] = values[key][0]
    v, f, info = curve.generate(kind, params, device)
    info.update(operations=["add", "cut", "cut"], triangles=len(f))
    return _finish(data, name, v, f, info, values, transforms, export)
