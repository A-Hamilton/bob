import time as _tm
print('MARK start', _tm.time(), flush=True)
OUT_PATH = '/tmp/gear_blank.glb'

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

gear = cyl("hub", 1.0, 0.4, 64)
print('MARK 0', _tm.time(), flush=True)
bm = bmesh.new()
for i in range(16):
    m = Matrix.Rotation(2 * math.pi * i / 16, 4, 'Z') @ Matrix.Translation((1.05, 0, 0)) @ Matrix.Diagonal((0.3, 0.2, 0.4, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)
bool_op(gear, make_obj("teeth", bm), 'UNION')
print('MARK 1', _tm.time(), flush=True)
bool_op(gear, cyl("bore", 0.25, 0.6, 32), 'DIFFERENCE')
print('MARK 2', _tm.time(), flush=True)
bpy.ops.export_scene.gltf(filepath=OUT_PATH, export_format='GLB', export_yup=False)
print('MARK export', _tm.time(), flush=True)
