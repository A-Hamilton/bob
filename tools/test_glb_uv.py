"""Run with python tools/test_glb_uv.py. Only the stdlib is needed."""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

from glb_uv import add_uvs, main, read_glb, write_glb

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(HERE, '..', 'bench', 'check_glb.py')


def tiny_glb(path, tscale=None, with_uv=False):
    """Two triangles in glTF y-up: one facing up (Bob +z), one facing +x."""
    pos = [(0.5, 2.0, -0.25), (1.5, 2.0, -0.25), (0.5, 2.0, -1.25),
           (3.0, 0.4, -0.6), (3.0, 1.4, -0.6), (3.0, 0.4, -1.6)]
    nrm = [(0, 1, 0)] * 3 + [(1, 0, 0)] * 3
    idx = [0, 2, 1, 3, 4, 5]
    binary = bytearray()
    for p in pos:
        binary += struct.pack('<3f', *p)
    for n in nrm:
        binary += struct.pack('<3f', *n)
    for i in idx:
        binary += struct.pack('<H', i)
    binary += b'\0' * (-len(binary) % 4)
    mat = {'name': 'm', 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1]}}
    if tscale:
        mat['extras'] = {'bob_tscale': tscale}
    attrs = {'POSITION': 0, 'NORMAL': 1}
    doc = {
        'asset': {'version': '2.0', 'generator': 'test'},
        'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'p'}],
        'meshes': [{'name': 'p', 'primitives': [{'attributes': attrs, 'indices': 2, 'material': 0}]}],
        'materials': [mat],
        'buffers': [{'byteLength': len(binary)}],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': 0, 'byteLength': 72, 'target': 34962},
            {'buffer': 0, 'byteOffset': 72, 'byteLength': 72, 'target': 34962},
            {'buffer': 0, 'byteOffset': 144, 'byteLength': 12, 'target': 34963}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 6, 'type': 'VEC3',
             'min': [min(p[k] for p in pos) for k in range(3)], 'max': [max(p[k] for p in pos) for k in range(3)]},
            {'bufferView': 1, 'componentType': 5126, 'count': 6, 'type': 'VEC3', 'min': [0, 0, 0], 'max': [1, 1, 0]},
            {'bufferView': 2, 'componentType': 5123, 'count': 6, 'type': 'SCALAR', 'min': [0], 'max': [5]}],
    }
    if with_uv:
        binary += struct.pack('<12f', *([0.0] * 12))
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': 156, 'byteLength': 48, 'target': 34962})
        doc['accessors'].append({'bufferView': 3, 'componentType': 5126, 'count': 6, 'type': 'VEC2', 'min': [0, 0], 'max': [0, 0]})
        attrs['TEXCOORD_0'] = 3
        doc['buffers'][0]['byteLength'] = len(binary)
    write_glb(path, doc, binary)


def uvs_of(path):
    doc, binary = read_glb(path)
    acc = doc['accessors'][doc['meshes'][0]['primitives'][0]['attributes']['TEXCOORD_0']]
    view = doc['bufferViews'][acc['bufferView']]
    start = view['byteOffset'] + acc.get('byteOffset', 0)
    return doc, [struct.unpack_from('<2f', binary, start + 8 * i) for i in range(acc['count'])]


class UvTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.src = os.path.join(self.dir.name, 'in.glb')
        self.dst = os.path.join(self.dir.name, 'out.glb')

    def tearDown(self):
        self.dir.cleanup()

    def test_projection_matches_renderer_axes(self):
        tiny_glb(self.src)
        self.assertEqual(main([self.src, self.dst]), 0)
        doc, uvs = uvs_of(self.dst)
        # Faces up in Bob (+z): u = x, v = y (Bob y = -glTF z), v flipped for glTF.
        self.assertEqual(uvs[0], (0.5, -0.25))
        self.assertEqual(uvs[1], (1.5, -0.25))
        self.assertEqual(uvs[2], (0.5, -1.25))
        # Faces +x: u = Bob y, v = Bob z (= glTF y), v flipped.
        self.assertEqual(uvs[3], (0.6000000238418579, -0.4000000059604645))
        self.assertEqual(uvs[4], (0.6000000238418579, -1.399999976158142))
        self.assertEqual(uvs[5], (1.600000023841858, -0.4000000059604645))
        self.assertNotIn('doubleSided', doc['materials'][0])

    def test_tile_scale_from_material(self):
        tiny_glb(self.src, tscale=0.5)
        main([self.src, self.dst])
        _, uvs = uvs_of(self.dst)
        self.assertEqual(uvs[1], (3.0, -0.5))

    def test_double_sided_and_existing_uvs_kept(self):
        tiny_glb(self.src, with_uv=True)
        main([self.src, self.dst, '--double-sided'])
        doc, uvs = uvs_of(self.dst)
        self.assertTrue(doc['materials'][0]['doubleSided'])
        self.assertEqual(uvs, [(0.0, 0.0)] * 6)
        self.assertEqual(len(doc['accessors']), 4)

    def test_output_passes_structural_check(self):
        tiny_glb(self.src, tscale=2.0)
        main([self.src, self.dst, '--double-sided'])
        done = subprocess.run([sys.executable, CHECK, self.dst], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_bob_glb_if_binary_present(self):
        bob = os.environ.get('BOB') or os.path.join(HERE, '..', 'dist', 'bob-linux-x86_64')
        try:
            subprocess.run([bob, 'version'], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest('no runnable bob binary here (set BOB=)')
        pipe = os.path.join(self.dir.name, 'p.pipe')
        with open(pipe, 'w') as f:
            f.write('p = box(1, 1, 1) | bevel(vertical, 0.1, segs=3) | mat("m", tscale=0.25)\n')
        raw = os.path.join(self.dir.name, 'raw.glb')
        subprocess.run([bob, 'eval', '--out', raw, pipe], check=True, capture_output=True)
        main([raw, self.dst])
        doc, uvs = uvs_of(self.dst)
        self.assertGreater(len(uvs), 0)
        done = subprocess.run([sys.executable, CHECK, self.dst], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == '__main__':
    unittest.main()
