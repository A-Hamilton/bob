#!/usr/bin/env python3
"""Structural glTF 2.0 check for GLB files written by Bob.

Parses the GLB container and the JSON chunk, then verifies buffers,
bufferViews, accessors (ranges, min/max, index bounds, unit normals),
materials, meshes, nodes, KHR_lights_punctual lights and the camera
(including that the camera has no roll). Exit status 1 on any error.

usage: check_glb.py FILE.glb [...]
"""
import json, math, struct, sys

COMP = {5120: (1, 'b'), 5121: (1, 'B'), 5122: (2, 'h'), 5123: (2, 'H'), 5125: (4, 'I'), 5126: (4, 'f')}
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
KNOWN_EXT = {'KHR_lights_punctual', 'KHR_materials_emissive_strength', 'KHR_materials_transmission',
             'KHR_materials_ior', 'KHR_materials_clearcoat', 'KHR_materials_sheen'}


def check(path):
    errs, notes = [], []
    data = open(path, 'rb').read()
    magic, ver, total = struct.unpack_from('<III', data, 0)
    if magic != 0x46546C67 or ver != 2:
        return ['bad GLB header'], notes
    if total != len(data):
        errs.append('header length %d != file size %d' % (total, len(data)))
    jlen, jtype = struct.unpack_from('<II', data, 12)
    if jtype != 0x4E4F534A or jlen % 4:
        errs.append('JSON chunk type/alignment')
    g = json.loads(data[20:20 + jlen].decode('utf-8'))
    off = 20 + jlen
    blen, btype = struct.unpack_from('<II', data, off)
    if btype != 0x004E4942 or blen % 4:
        errs.append('BIN chunk type/alignment')
    bin_ = data[off + 8: off + 8 + blen]

    if g.get('asset', {}).get('version') != '2.0':
        errs.append('asset.version must be "2.0"')
    bufs = g.get('buffers', [])
    if len(bufs) != 1 or bufs[0]['byteLength'] > blen:
        errs.append('buffer 0 byteLength %s > BIN chunk %d' % (bufs[0].get('byteLength') if bufs else None, blen))
    used = set(g.get('extensionsUsed', []))
    for e in used - KNOWN_EXT:
        notes.append('unknown extension ' + e)

    views = g.get('bufferViews', [])
    for i, v in enumerate(views):
        if v['buffer'] != 0 or v.get('byteOffset', 0) + v['byteLength'] > bufs[0]['byteLength']:
            errs.append('bufferView %d out of range' % i)
        if v.get('byteOffset', 0) % 4:
            errs.append('bufferView %d misaligned' % i)

    acc = g.get('accessors', [])
    values = []
    for i, a in enumerate(acc):
        size, fmt = COMP[a['componentType']]
        n = NCOMP[a['type']]
        if a['count'] < 1:
            errs.append('accessor %d count < 1' % i)
        v = views[a['bufferView']]
        start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        need = a['count'] * n * size
        if a.get('byteOffset', 0) + need > v['byteLength']:
            errs.append('accessor %d overruns its bufferView' % i)
            values.append(None)
            continue
        vals = struct.unpack_from('<%d%s' % (a['count'] * n, fmt), bin_, start)
        if fmt == 'f' and any(not math.isfinite(x) for x in vals):
            errs.append('accessor %d has NaN/inf' % i)
        if 'min' in a or 'max' in a:
            for c in range(n):
                col = vals[c::n]
                if abs(min(col) - a['min'][c]) > 1e-4 or abs(max(col) - a['max'][c]) > 1e-4:
                    errs.append('accessor %d min/max mismatch' % i)
                    break
        values.append((n, vals))

    mats = g.get('materials', [])
    for i, m in enumerate(mats):
        p = m.get('pbrMetallicRoughness', {})
        for k in ('metallicFactor', 'roughnessFactor'):
            if not 0 <= p.get(k, 1) <= 1:
                errs.append('material %d %s out of [0,1]' % (i, k))
        if any(not 0 <= c <= 1 for c in p.get('baseColorFactor', [1, 1, 1, 1])):
            errs.append('material %d baseColorFactor out of [0,1]' % i)
        if any(not 0 <= c <= 1 for c in m.get('emissiveFactor', [0, 0, 0])):
            errs.append('material %d emissiveFactor out of [0,1]' % i)
        for e in m.get('extensions', {}):
            if e not in used:
                errs.append('material %d uses %s not in extensionsUsed' % (i, e))

    for i, me in enumerate(g.get('meshes', [])):
        for pr in me['primitives']:
            pos = pr['attributes']['POSITION']
            if 'min' not in acc[pos] or 'max' not in acc[pos]:
                errs.append('mesh %d POSITION without min/max' % i)
            nv = acc[pos]['count']
            if 'NORMAL' in pr['attributes']:
                nr = values[pr['attributes']['NORMAL']]
                if acc[pr['attributes']['NORMAL']]['count'] != nv:
                    errs.append('mesh %d NORMAL count mismatch' % i)
                elif nr:
                    bad = sum(1 for k in range(0, len(nr[1]), 3)
                              if abs(math.sqrt(nr[1][k] ** 2 + nr[1][k + 1] ** 2 + nr[1][k + 2] ** 2) - 1) > 1e-3)
                    if bad:
                        errs.append('mesh %d has %d non-unit normals' % (i, bad))
            if 'indices' in pr:
                iv = values[pr['indices']]
                if iv and max(iv[1]) >= nv:
                    errs.append('mesh %d index out of range' % i)
                if acc[pr['indices']]['count'] % 3:
                    errs.append('mesh %d index count not a multiple of 3' % i)
            if pr.get('material', 0) >= len(mats):
                errs.append('mesh %d material index out of range' % i)

    lights = g.get('extensions', {}).get('KHR_lights_punctual', {}).get('lights', [])
    if lights and 'KHR_lights_punctual' not in used:
        errs.append('lights present but KHR_lights_punctual not in extensionsUsed')
    for i, l in enumerate(lights):
        if l['type'] not in ('directional', 'point', 'spot'):
            errs.append('light %d bad type' % i)
        if l.get('intensity', 1) < 0:
            errs.append('light %d negative intensity' % i)
        if l['type'] == 'spot':
            s = l.get('spot', {})
            inner, outer = s.get('innerConeAngle', 0), s.get('outerConeAngle', math.pi / 4)
            if not (0 <= inner < outer <= math.pi / 2):
                errs.append('light %d spot angles %s %s invalid' % (i, inner, outer))
        notes.append('light %d: %s intensity %.3g' % (i, l['type'], l.get('intensity', 1)))

    nodes = g.get('nodes', [])
    cams = g.get('cameras', [])
    for i, nd in enumerate(nodes):
        if 'mesh' in nd and nd['mesh'] >= len(g.get('meshes', [])):
            errs.append('node %d mesh out of range' % i)
        if 'rotation' in nd:
            q = nd['rotation']
            if abs(math.sqrt(sum(c * c for c in q)) - 1) > 1e-5:
                errs.append('node %d rotation not unit' % i)
        li = nd.get('extensions', {}).get('KHR_lights_punctual', {}).get('light')
        if li is not None and li >= len(lights):
            errs.append('node %d light out of range' % i)
        if 'camera' in nd:
            c = cams[nd['camera']]
            pp = c.get('perspective', {})
            if not pp.get('yfov', 0) > 0 or not pp.get('znear', 0) > 0:
                errs.append('camera yfov/znear must be > 0')
            x, y, z, w = nd.get('rotation', [0, 0, 0, 1])
            # Local +X axis in world space; no roll means it stays horizontal.
            rx = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
            if abs(rx[1]) > 1e-4:
                errs.append('camera has roll (right axis y = %.4f)' % rx[1])
            fwd = (-(2 * (x * z + w * y)), -(2 * (y * z - w * x)), -(1 - 2 * (x * x + y * y)))
            notes.append('camera at %s looking %s' % ([round(t, 3) for t in nd.get('translation', [0, 0, 0])],
                                                        [round(t, 3) for t in fwd]))
    for r in g['scenes'][g.get('scene', 0)]['nodes']:
        if r >= len(nodes):
            errs.append('scene root %d out of range' % r)
    notes.append('%d nodes, %d meshes, %d materials, %d accessors, %d lights, %d cameras' %
                 (len(nodes), len(g.get('meshes', [])), len(mats), len(acc), len(lights), len(cams)))
    return errs, notes


if __name__ == '__main__':
    bad = 0
    for p in sys.argv[1:]:
        errs, notes = check(p)
        for n in notes:
            print('  ' + n)
        for e in errs:
            print('  ERROR ' + e)
        print('%s: %s' % (p, 'FAIL' if errs else 'ok'))
        bad += bool(errs)
    sys.exit(1 if bad else 0)
