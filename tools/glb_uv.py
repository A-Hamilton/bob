#!/usr/bin/env python3
"""Add box-projected UVs to a Bob GLB so game engines can texture it.

Bob's GLBs carry positions and normals but no TEXCOORD_0. The path tracer
maps photo textures by triplanar (box) projection in world space, so a
mesh needs no UVs inside Bob; engines such as Unity, Godot or Unreal
need a UV set before they can put any texture on it.

This writes one TEXCOORD_0 per primitive by the same projection the
renderer uses (src/render.rt, `tri`): each vertex takes the plane its
normal faces most, with tiles `bob_tscale` metres wide (from the
material's extras, else --scale). Bob welds a vertex only where position
and normal match, so every vertex has one normal and one projection.

It is the dominant-axis version of the renderer's blend: on flat faces
the two match exactly; where a smooth surface turns between axes the
renderer fades and this shows a seam. Tiles are square; a non-square
picture tiles as tall as its aspect in Bob.

--double-sided also marks every material doubleSided, for engines that
cull back faces of open or thin parts.

usage: glb_uv.py IN.glb OUT.glb [--scale METRES] [--double-sided]
"""
import argparse
import json
import math
import struct
import sys

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
FLOAT = 5126


def read_glb(path):
    data = open(path, 'rb').read()
    magic, version, length = struct.unpack_from('<III', data, 0)
    if magic != GLB_MAGIC or version != 2:
        raise ValueError(f'{path}: not a glTF 2.0 GLB')
    off, doc, binary = 12, None, b''
    while off < length:
        size, kind = struct.unpack_from('<II', data, off)
        chunk = data[off + 8:off + 8 + size]
        if kind == JSON_CHUNK:
            doc = json.loads(chunk)
        elif kind == BIN_CHUNK:
            binary = chunk
        off += 8 + size
    if doc is None:
        raise ValueError(f'{path}: no JSON chunk')
    return doc, bytearray(binary)


def write_glb(path, doc, binary):
    js = json.dumps(doc, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    binary = bytes(binary) + b'\0' * (-len(binary) % 4)
    total = 12 + 8 + len(js) + (8 + len(binary) if binary else 0)
    out = struct.pack('<III', GLB_MAGIC, 2, total) + struct.pack('<II', len(js), JSON_CHUNK) + js
    if binary:
        out += struct.pack('<II', len(binary), BIN_CHUNK) + binary
    with open(path, 'wb') as f:
        f.write(out)


def read_vec3(doc, binary, index):
    acc = doc['accessors'][index]
    if acc['componentType'] != FLOAT or acc['type'] != 'VEC3':
        raise ValueError(f'accessor {index}: expected float VEC3')
    view = doc['bufferViews'][acc['bufferView']]
    start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = view.get('byteStride', 12)
    return [struct.unpack_from('<3f', binary, start + i * stride) for i in range(acc['count'])]


def bob_axes(v):
    """glTF y-up back to Bob's z-up (the inverse of `yup` in src/export.rt)."""
    x, y, z = v
    return x, -z, y


def box_uv(p, n, scale):
    """The plane n faces most, as in render.rt `tri`; v flipped for glTF's top-left origin."""
    ax, ay, az = (abs(c) for c in n)
    if ax >= ay and ax >= az:
        u, v = p[1], p[2]
    elif ay >= az:
        u, v = p[0], p[2]
    else:
        u, v = p[0], p[1]
    return u / scale, -v / scale


def material_scale(doc, index, fallback):
    if index is None:
        return fallback
    extras = doc.get('materials', [])[index].get('extras') or {}
    s = extras.get('bob_tscale')
    return s if isinstance(s, (int, float)) and s > 0 and math.isfinite(s) else fallback


def add_uvs(doc, binary, scale=1.0, double_sided=False):
    """Give every primitive without TEXCOORD_0 a box-projected one. Returns how many got one."""
    done = 0
    for mesh in doc.get('meshes', []):
        for prim in mesh.get('primitives', []):
            attrs = prim.get('attributes', {})
            if 'TEXCOORD_0' in attrs or 'POSITION' not in attrs or 'NORMAL' not in attrs:
                continue
            pos = read_vec3(doc, binary, attrs['POSITION'])
            nrm = read_vec3(doc, binary, attrs['NORMAL'])
            s = material_scale(doc, prim.get('material'), scale)
            uvs = [box_uv(bob_axes(p), bob_axes(n), s) for p, n in zip(pos, nrm)]
            binary.extend(b'\0' * (-len(binary) % 4))
            start = len(binary)
            for u, v in uvs:
                binary.extend(struct.pack('<2f', u, v))
            doc.setdefault('bufferViews', []).append({'buffer': 0, 'byteOffset': start, 'byteLength': 8 * len(uvs), 'target': 34962})
            doc.setdefault('accessors', []).append({
                'bufferView': len(doc['bufferViews']) - 1, 'componentType': FLOAT, 'count': len(uvs), 'type': 'VEC2',
                'min': [min(u for u, _ in uvs), min(v for _, v in uvs)],
                'max': [max(u for u, _ in uvs), max(v for _, v in uvs)]})
            attrs['TEXCOORD_0'] = len(doc['accessors']) - 1
            done += 1
    if double_sided:
        for mat in doc.get('materials', []):
            mat['doubleSided'] = True
    if doc.get('buffers'):
        doc['buffers'][0]['byteLength'] = len(binary)
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--scale', type=float, default=1.0, help='tile width in metres when a material has no bob_tscale (default 1)')
    ap.add_argument('--double-sided', action='store_true', help='mark every material doubleSided')
    a = ap.parse_args(argv)
    if not (a.scale > 0 and math.isfinite(a.scale)):
        ap.error('--scale must be a positive number')
    doc, binary = read_glb(a.src)
    if not doc.get('buffers'):
        doc['buffers'] = [{'byteLength': 0}]
    n = add_uvs(doc, binary, a.scale, a.double_sided)
    write_glb(a.dst, doc, binary)
    print(f'{a.dst}: TEXCOORD_0 added to {n} primitive(s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
