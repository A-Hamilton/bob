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
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) < 12:
        return ['truncated GLB header (%d bytes)' % len(data)], notes
    magic, ver, total = struct.unpack_from('<III', data, 0)
    if magic != 0x46546C67 or ver != 2:
        return ['bad GLB header'], notes
    if total != len(data):
        errs.append('header length %d != file size %d' % (total, len(data)))
    if len(data) < 20:
        return errs + ['missing JSON chunk'], notes
    jlen, jtype = struct.unpack_from('<II', data, 12)
    if jtype != 0x4E4F534A or jlen % 4:
        errs.append('JSON chunk type/alignment')
    if 20 + jlen > len(data):
        return errs + ['JSON chunk runs past end of file'], notes
    try:
        g = json.loads(data[20:20 + jlen].decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return errs + ['JSON chunk is not valid JSON: %s' % e], notes
    if not isinstance(g, dict):
        return errs + ['JSON chunk is not an object'], notes
    off = 20 + jlen
    blen, btype = 0, 0
    bin_ = b''
    has_bin = off + 8 <= len(data)
    if has_bin:
        blen, btype = struct.unpack_from('<II', data, off)
        if btype != 0x004E4942 or blen % 4:
            errs.append('BIN chunk type/alignment')
        if off + 8 + blen > len(data):
            errs.append('BIN chunk runs past end of file')
        bin_ = data[off + 8: off + 8 + blen]

    def array(key):
        if key not in g:
            return []
        v = g[key]
        if not isinstance(v, list):
            errs.append('%s must be an array' % key)
            return []
        return v

    asset = g.get('asset') or {}
    if not isinstance(asset, dict) or asset.get('version') != '2.0':
        errs.append('asset.version must be "2.0"')
    bufs = array('buffers')
    if has_bin and not bufs:
        errs.append('BIN chunk present but no buffer 0 declared')
    if len(bufs) > 1:
        errs.append('expected at most 1 buffer, found %d' % len(bufs))
    elif bufs and (not isinstance(bufs[0], dict) or bufs[0].get('byteLength', 0) > blen):
        errs.append('buffer 0 byteLength %s > BIN chunk %d' % (bufs[0].get('byteLength') if isinstance(bufs[0], dict) else None, blen))
    buf_len = bufs[0].get('byteLength', 0) if bufs and isinstance(bufs[0], dict) else 0
    used = set(array('extensionsUsed'))
    for e in used - KNOWN_EXT:
        notes.append('unknown extension ' + e)

    views = array('bufferViews')
    for i, v in enumerate(views):
        if not isinstance(v, dict):
            errs.append('bufferView %d is not an object' % i)
            continue
        if v.get('buffer') != 0 or v.get('byteOffset', 0) + v.get('byteLength', 0) > buf_len:
            errs.append('bufferView %d out of range' % i)
        if v.get('byteOffset', 0) % 4:
            errs.append('bufferView %d misaligned' % i)

    acc = array('accessors')
    values = []
    for i, a in enumerate(acc):
        if not isinstance(a, dict):
            errs.append('accessor %d is not an object' % i)
            values.append(None)
            continue
        ct, typ = a.get('componentType'), a.get('type')
        if ct not in COMP or typ not in NCOMP:
            errs.append('accessor %d has unknown componentType/type' % i)
            values.append(None)
            continue
        size, fmt = COMP[ct]
        n = NCOMP[typ]
        count = a.get('count', 0)
        if not isinstance(count, int) or count < 1:
            errs.append('accessor %d count < 1' % i)
            values.append(None)
            continue
        bv = a.get('bufferView')
        if bv is None:
            errs.append('accessor %d: %s accessors are not supported' % (i, 'sparse' if 'sparse' in a else 'zero-initialized'))
            values.append(None)
            continue
        if not isinstance(bv, int) or not 0 <= bv < len(views):
            errs.append('accessor %d bufferView index out of range' % i)
            values.append(None)
            continue
        v = views[bv]
        if not isinstance(v, dict):
            values.append(None)
            continue
        start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        element_size = n * size
        stride = v.get('byteStride', element_size)
        if 'byteStride' in v and (not isinstance(stride, int)
                                  or not element_size <= stride <= 252 or stride % 4):
            errs.append('accessor %d has invalid byte stride' % i)
            values.append(None)
            continue
        need = (count - 1) * stride + element_size
        if a.get('byteOffset', 0) + need > v.get('byteLength', 0):
            errs.append('accessor %d overruns its bufferView' % i)
            values.append(None)
            continue
        try:
            if stride == element_size:
                vals = struct.unpack_from('<%d%s' % (count * n, fmt), bin_, start)
            else:
                unpack = struct.Struct('<%d%s' % (n, fmt)).unpack_from
                vals = tuple(x for j in range(count) for x in unpack(bin_, start + j * stride))
        except struct.error:
            errs.append('accessor %d data runs past the end of the BIN chunk' % i)
            values.append(None)
            continue
        if fmt == 'f' and any(not math.isfinite(x) for x in vals):
            errs.append('accessor %d has NaN/inf' % i)
        if 'min' in a or 'max' in a:
            if 'min' not in a or 'max' not in a:
                errs.append('accessor %d has only one of min/max' % i)
            elif not isinstance(a['min'], list) or not isinstance(a['max'], list) or len(a['min']) != n or len(a['max']) != n:
                errs.append('accessor %d min/max length != %d' % (i, n))
            else:
                for c in range(n):
                    col = vals[c::n]
                    if abs(min(col) - a['min'][c]) > 1e-4 or abs(max(col) - a['max'][c]) > 1e-4:
                        errs.append('accessor %d min/max mismatch' % i)
                        break
        values.append((n, vals))

    mats = array('materials')
    for i, m in enumerate(mats):
        if not isinstance(m, dict):
            errs.append('material %d is not an object' % i)
            continue
        p = m.get('pbrMetallicRoughness') if isinstance(m.get('pbrMetallicRoughness'), dict) else {}
        for k in ('metallicFactor', 'roughnessFactor'):
            if not 0 <= p.get(k, 1) <= 1:
                errs.append('material %d %s out of [0,1]' % (i, k))
        if any(not 0 <= c <= 1 for c in p.get('baseColorFactor', [1, 1, 1, 1])):
            errs.append('material %d baseColorFactor out of [0,1]' % i)
        if any(not 0 <= c <= 1 for c in m.get('emissiveFactor', [0, 0, 0])):
            errs.append('material %d emissiveFactor out of [0,1]' % i)
        mext = m.get('extensions') if isinstance(m.get('extensions'), dict) else {}
        for e in mext:
            if e not in used:
                errs.append('material %d uses %s not in extensionsUsed' % (i, e))

    meshes = array('meshes')
    for i, me in enumerate(meshes):
        if not isinstance(me, dict):
            errs.append('mesh %d is not an object' % i)
            continue
        for pr in (me.get('primitives') if isinstance(me.get('primitives'), list) else []):
            if not isinstance(pr, dict):
                errs.append('mesh %d primitive is not an object' % i)
                continue
            attrs = pr.get('attributes') if isinstance(pr.get('attributes'), dict) else {}
            pos = attrs.get('POSITION')
            if not isinstance(pos, int) or not 0 <= pos < len(acc) or not isinstance(acc[pos], dict):
                errs.append('mesh %d primitive without a valid POSITION accessor' % i)
                continue
            if 'min' not in acc[pos] or 'max' not in acc[pos]:
                errs.append('mesh %d POSITION without min/max' % i)
            nv = acc[pos].get('count', 0)
            if 'NORMAL' in attrs:
                ni = attrs['NORMAL']
                if not isinstance(ni, int) or not 0 <= ni < len(acc) or not isinstance(acc[ni], dict):
                    errs.append('mesh %d NORMAL accessor out of range' % i)
                elif acc[ni].get('count') != nv:
                    errs.append('mesh %d NORMAL count mismatch' % i)
                elif values[ni]:
                    nr = values[ni]
                    bad = sum(1 for k in range(0, len(nr[1]), 3)
                              if abs(math.sqrt(nr[1][k] ** 2 + nr[1][k + 1] ** 2 + nr[1][k + 2] ** 2) - 1) > 1e-3)
                    if bad:
                        errs.append('mesh %d has %d non-unit normals' % (i, bad))
            if 'indices' in pr:
                ii = pr['indices']
                if not isinstance(ii, int) or not 0 <= ii < len(acc) or not isinstance(acc[ii], dict):
                    errs.append('mesh %d indices accessor out of range' % i)
                else:
                    iv = values[ii]
                    if iv and max(iv[1]) >= nv:
                        errs.append('mesh %d index out of range' % i)
                    if acc[ii].get('count', 0) % 3:
                        errs.append('mesh %d index count not a multiple of 3' % i)
            if 'material' in pr and (not isinstance(pr['material'], int) or not 0 <= pr['material'] < len(mats)):
                errs.append('mesh %d material index out of range' % i)

    ext = g.get('extensions') if isinstance(g.get('extensions'), dict) else {}
    lp = ext.get('KHR_lights_punctual') if isinstance(ext.get('KHR_lights_punctual'), dict) else {}
    lights = lp.get('lights') if isinstance(lp.get('lights'), list) else []
    if lights and 'KHR_lights_punctual' not in used:
        errs.append('lights present but KHR_lights_punctual not in extensionsUsed')
    for i, l in enumerate(lights):
        if not isinstance(l, dict):
            errs.append('light %d is not an object' % i)
            continue
        lt = l.get('type')
        if lt not in ('directional', 'point', 'spot'):
            errs.append('light %d bad type' % i)
        if l.get('intensity', 1) < 0:
            errs.append('light %d negative intensity' % i)
        if lt == 'spot':
            s = l.get('spot') if isinstance(l.get('spot'), dict) else {}
            inner, outer = s.get('innerConeAngle', 0), s.get('outerConeAngle', math.pi / 4)
            if not (0 <= inner < outer <= math.pi / 2):
                errs.append('light %d spot angles %s %s invalid' % (i, inner, outer))
        notes.append('light %d: %s intensity %.3g' % (i, lt, l.get('intensity', 1)))

    nodes = array('nodes')
    cams = array('cameras')
    for i, nd in enumerate(nodes):
        if not isinstance(nd, dict):
            errs.append('node %d is not an object' % i)
            continue
        if 'mesh' in nd and (not isinstance(nd['mesh'], int) or nd['mesh'] >= len(meshes)):
            errs.append('node %d mesh out of range' % i)
        rot = nd.get('rotation', [0, 0, 0, 1])
        if 'rotation' in nd:
            if not isinstance(rot, list) or len(rot) != 4 or abs(math.sqrt(sum(c * c for c in rot)) - 1) > 1e-5:
                errs.append('node %d rotation not unit' % i)
                rot = [0, 0, 0, 1]
        nde = nd.get('extensions') if isinstance(nd.get('extensions'), dict) else {}
        lnode = nde.get('KHR_lights_punctual') if isinstance(nde.get('KHR_lights_punctual'), dict) else {}
        li = lnode.get('light')
        if li is not None and (not isinstance(li, int) or li >= len(lights)):
            errs.append('node %d light out of range' % i)
        if 'camera' in nd:
            ci = nd['camera']
            if not isinstance(ci, int) or not 0 <= ci < len(cams):
                errs.append('node %d camera out of range' % i)
                continue
            c = cams[ci]
            if not isinstance(c, dict):
                errs.append('node %d camera is not an object' % i)
                continue
            pp = c.get('perspective') if isinstance(c.get('perspective'), dict) else {}
            if not pp.get('yfov', 0) > 0 or not pp.get('znear', 0) > 0:
                errs.append('camera yfov/znear must be > 0')
            x, y, z, w = rot
            # Local +X axis in world space; no roll means it stays horizontal.
            rx = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
            if abs(rx[1]) > 1e-4:
                errs.append('camera has roll (right axis y = %.4f)' % rx[1])
            fwd = (-(2 * (x * z + w * y)), -(2 * (y * z - w * x)), -(1 - 2 * (x * x + y * y)))
            notes.append('camera at %s looking %s' % ([round(t, 3) for t in nd.get('translation', [0, 0, 0])],
                                                        [round(t, 3) for t in fwd]))
    scenes = array('scenes')
    if scenes:
        si = g.get('scene', 0)
        if not isinstance(si, int) or not 0 <= si < len(scenes):
            errs.append('scene index %s out of range' % si)
        elif isinstance(scenes[si], dict):
            for r in (scenes[si].get('nodes') if isinstance(scenes[si].get('nodes'), list) else []):
                if not isinstance(r, int) or not 0 <= r < len(nodes):
                    errs.append('scene root %s out of range' % r)
    notes.append('%d nodes, %d meshes, %d materials, %d accessors, %d lights, %d cameras' %
                 (len(nodes), len(meshes), len(mats), len(acc), len(lights), len(cams)))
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
