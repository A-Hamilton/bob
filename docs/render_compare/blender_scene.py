# Cycles side of the Bob vs Cycles comparison; run by run_compare.py as
#   blender -b --factory-startup --python blender_scene.py -- OUT.png SPP DENOISE
# Builds the same scene as scene.pipe and prints RENDER_SECONDS=<render-only time>.
import bpy, math, sys, time
from mathutils import Vector

out, spp, denoise = sys.argv[-3], int(sys.argv[-2]), sys.argv[-1] == '1'
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

def principled(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m

bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.5, location=(-0.55, 0, 0.5))
bpy.ops.object.shade_smooth()
bpy.context.object.data.materials.append(principled('ball', (0.8, 0.2, 0.15), 0.4))
bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.6, 0.2, 0.4), rotation=(0, 0, math.radians(30)))
bpy.context.object.data.materials.append(principled('cube', (0.75, 0.75, 0.75), 0.3, 1.0))
bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, 0))
bpy.context.object.data.materials.append(principled('ground', (0.5, 0.5, 0.5), 0.8))

ld = bpy.data.lights.new('key', 'AREA')
ld.shape = 'SQUARE'
ld.size = 1.5
ld.energy = 300
lo = bpy.data.objects.new('key', ld)
lo.location = (-1.5, -2.0, 3.0)
lo.rotation_euler = (Vector((0, 0, 0.3)) - lo.location).to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.collection.objects.link(lo)

cd = bpy.data.cameras.new('cam')
cd.sensor_fit = 'VERTICAL'
cd.angle_y = math.radians(35)
co = bpy.data.objects.new('cam', cd)
co.location = (2.5, -4.0, 2.2)
co.rotation_euler = (Vector((0, 0, 0.4)) - co.location).to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.collection.objects.link(co)

sc = bpy.context.scene
sc.camera = co
w = bpy.data.worlds.new('w')
w.use_nodes = True
w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.1, 0.1, 0.12, 1)
sc.world = w
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = spp
sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = denoise
sc.cycles.max_bounces = 6
sc.render.threads_mode = 'FIXED'
sc.render.threads = 4
sc.render.resolution_x, sc.render.resolution_y = 640, 480
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = 'Standard'
sc.render.filepath = out
t = time.perf_counter()
bpy.ops.render.render(write_still=True)
print('RENDER_SECONDS=%.3f' % (time.perf_counter() - t))
