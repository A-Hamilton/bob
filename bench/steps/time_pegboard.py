import time as _tm
print('MARK start', _tm.time(), flush=True)
OUT_PATH = '/tmp/pegboard.glb'

import bpy, bmesh, math
from mathutils import Vector, Matrix

bpy.ops.wm.read_factory_settings(use_empty=True)

def make_obj(name, bm):
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj

def bool_op(target, cutter, op='DIFFERENCE'):
    mod = target.modifiers.new(name="Bool", type='BOOLEAN')
    mod.operation = op
    mod.solver = 'EXACT'
    mod.object = cutter
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)
    return target

def box(name, sx, sy, sz, loc=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(loc) @ Matrix.Diagonal((sx, sy, sz, 1.0)))
    return make_obj(name, bm)

def cyl(name, r, h, segs=32, loc=(0,0,0), rot=(0,0,0)):
    bm = bmesh.new()
    m = Matrix.Translation(loc) @ Matrix.Rotation(rot[0], 4, 'X') @ Matrix.Rotation(rot[1], 4, 'Y') @ Matrix.Rotation(rot[2], 4, 'Z')
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r, radius2=r, depth=h, matrix=m)
    return make_obj(name, bm)

def cone(name, r1, r2, h, segs=32, loc=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=h, matrix=Matrix.Translation(loc))
    return make_obj(name, bm)

def sphere(name, r, u=32, v=16, loc=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r, matrix=Matrix.Translation(loc))
    return make_obj(name, bm)

def apply_mod(obj, mod):
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj

board = box("board", 3.0, 2.0, 0.2)
print('MARK 0', _tm.time(), flush=True)
holes = cyl("holes", 0.08, 0.4, 16, (-1.2, -0.7, 0))
arr = holes.modifiers.new("Array", 'ARRAY')
arr.count = 7
arr.use_relative_offset = False
arr.use_constant_offset = True
arr.constant_offset_displace = (0.4, 0, 0)
apply_mod(holes, arr)
bool_op(board, holes, 'DIFFERENCE')
print('MARK 1', _tm.time(), flush=True)
holes = cyl("holes", 0.08, 0.4, 16, (-1.2, 0.7, 0))
arr = holes.modifiers.new("Array", 'ARRAY')
arr.count = 7
arr.use_relative_offset = False
arr.use_constant_offset = True
arr.constant_offset_displace = (0.4, 0, 0)
apply_mod(holes, arr)
bool_op(board, holes, 'DIFFERENCE')
print('MARK 2', _tm.time(), flush=True)
bpy.ops.export_scene.gltf(filepath=OUT_PATH, export_format='GLB', export_yup=False)
print('MARK export', _tm.time(), flush=True)
