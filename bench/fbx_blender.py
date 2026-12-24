"""Import and evaluate Bob's binary FBX in Blender, including actual vertex positions.

    BOB=$PWD/target/bob-fbx blender -b --factory-startup --python-exit-code 1 -P bench/fbx_blender.py
"""
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-fbx")).resolve()


def export(source, path, *args):
    subprocess.run([BOB, "eval", "-q", "--out", path, *args, "-"], text=True,
                   input=source, cwd=ROOT, timeout=120, check=True)


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert bpy.ops.import_scene.fbx(filepath=str(path), anim_offset=0) == {"FINISHED"}
    return bpy.context.scene


def near(a, b, tol=0.00002):
    assert math.dist(a, b) < tol, (a, b)


def points(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [evaluated.matrix_world @ v.co for v in evaluated.data.vertices]


def compare_to_obj(scene, source, obj):
    export(source, obj)
    expected = {}
    for line in obj.read_text().splitlines():
        if line.startswith("o "):
            vertices = expected[line[2:]] = []
        if line.startswith("v "):
            vertices.append(tuple(map(float, line.split()[1:4])))
    assert expected
    for part, vertices in expected.items():
        got = points(scene.objects[part])
        assert len(got) == len(vertices)
        for a, b in zip(vertices, got):
            near(a, b)


def animation(folder, name, model):
    # Compare Blender's imported, evaluated animation to independent static
    # snapshots of the same script. Include both ends and a gimbal lock.
    path = folder / (name + ".fbx")
    export(model + "\nrender(frames=8, fps=8)", path)
    scene = load(path)
    assert bpy.data.actions and scene.render.fps == 8
    for frame in range(9):
        scene.frame_set(frame)
        compare_to_obj(scene, re.sub(r"\bt\b", str(frame / 8), model), folder / "frame.obj")
    print("ok", name, "9 frames")


def static(folder):
    path = folder / "assembly.fbx"
    export('''units("mm")
block=box(10,20,30) | mat(color="#3366ff", metallic=0.4, roughness=0.7)
group("assembly/blue",["block"],pivot=(0,0,1))
camera((50,-50,60),(0,0,10), fov=40)
light("point",at=(20,30,50),power=2)''', path, "--scene")
    scene = load(path)
    obj = scene.objects["block"]
    near(obj.dimensions, (0.01, 0.02, 0.03))
    near(obj.matrix_world.translation, (0, 0, 0.001))
    assert obj.parent.name == "blue" and obj.parent.parent.name == "assembly"
    assert obj.data.has_custom_normals and obj.data.uv_layers.active
    shader = obj.active_material.node_tree.nodes.get("Principled BSDF")
    near(shader.inputs["Base Color"].default_value[:3], (0.03310477, 0.13286832, 1))
    near((shader.inputs["Metallic"].default_value, shader.inputs["Roughness"].default_value), (0.4, 0.7))
    camera = scene.objects["Camera"]
    near(camera.matrix_world.to_quaternion() @ Vector((0, 0, -1)), Vector((-50, 50, -50)).normalized())
    near(scene.objects["point_0"].matrix_world.translation, (0.02, 0.03, 0.05))
    print("ok static scene")


def texture(folder):
    png = folder / "map.png"
    img = bpy.data.images.new("map", width=4, height=2, alpha=False)
    img.pixels[:] = [1.0, 0.0, 0.0, 1.0] * 8
    img.file_format = "PNG"
    img.filepath_raw = str(png)
    img.save()
    path = folder / "texture.fbx"
    export('cube=box(1) | mat(texture="' + png.as_posix() + '")', path)
    png.unlink()
    scene = load(path)
    nodes = scene.objects["cube"].active_material.node_tree.nodes
    image, = [n.image for n in nodes if n.type == "TEX_IMAGE"]
    assert image.packed_file and tuple(image.size) == (4, 2)
    near(image.pixels[:3], (1, 0, 0))
    print("ok embedded texture")


def instances(folder):
    path = folder / "instances.fbx"
    export('''_part=box(1,2,3) | mat("steel")
inst(_part, at=[(0,0,0),(1,2,3)], rot=[(0,0,0),(0,0,90)], scale=[(1,1,1),(2,3,4)])''',
           path, "--scene")
    scene = load(path)
    a, b = scene.objects["part_0"], scene.objects["part_1"]
    assert a.data == b.data
    near(b.dimensions, (2, 6, 12))
    near(b.matrix_world.translation, (1, 2, 3))
    near(b.matrix_world.to_quaternion() @ Vector((1, 0, 0)), (0, 1, 0))
    print("ok instanced geometry")


def camera_motion(folder):
    path = folder / "camera.fbx"
    export('''camera((t,-3,1), (0,0,0), fov=40+10*t, focus=2+t)
light("point", at=(0,1+t,2), color=(1,0.2+t/2,0), power=2+3*t)
render(frames=4, fps=4, size=(480,480))''', path)
    scene = load(path)
    camera = scene.objects["Camera"]
    for frame in range(5):
        scene.frame_set(frame)
        time = frame / 4
        near(camera.matrix_world.translation, (time, -3, 1))
        near(camera.matrix_world.to_quaternion() @ Vector((0, 0, -1)), Vector((-time, 3, -1)).normalized())
        near((camera.data.lens,), (18 / math.tan(math.radians(20+time*5)),))
        near((camera.data.dof.focus_distance,), (2+time,))
        near(scene.objects["point_0"].matrix_world.translation, (0, 1+time, 2))
    print("ok camera and light motion")


def posed(folder, model):
    path = folder / "posed.fbx"
    source = re.sub(r"\bt\b", "0.75", model)
    export(source, path)
    scene = load(path)
    assert not bpy.data.actions
    compare_to_obj(scene, source, folder / "posed.obj")
    print("ok static pose")


def character(folder):
    path = folder / "pip.fbx"
    export((ROOT / "examples/game_character.pipe").read_text(), path, "--shape", "blink=1")
    scene = load(path)
    rig, = [o for o in scene.objects if o.type == "ARMATURE"]
    meshes = [o for o in scene.objects if o.type == "MESH"]
    assert len(meshes) == 10 and all(o.find_armature() == rig for o in meshes)
    assert len(rig.data.bones) == 58
    actions = {a.name.split("|")[-1]: a for a in bpy.data.actions}
    assert set(actions) == {"idle", "walk", "run", "jump", "turn", "attack"}
    assert "blink" in scene.objects["eyes"].data.shape_keys.key_blocks
    # Switching actions can retain channels left unkeyed by the next one.
    # Walk must face the same way after a turn as it did before that turn.
    rig.animation_data.action = actions["walk"]
    scene.frame_set(9)
    before = points(scene.objects["sword"])
    rig.animation_data.action = actions["turn"]
    scene.frame_set(round(actions["turn"].frame_range[1]))
    assert math.dist(before[0], points(scene.objects["sword"])[0]) > 0.1
    rig.animation_data.action = actions["walk"]
    scene.frame_set(9)
    for a, b in zip(before, points(scene.objects["sword"]), strict=True):
        near(a, b)
    print("ok game character, 6 clips, action switching and blink")


def shapes(folder):
    path = folder / "shapes.fbx"
    export("blink=0\nheight=1\neye=box(1,height,1-blink*0.8)", path, "--shape", "blink=1", "--shape", "height=2")
    eye = load(path).objects["eye"]
    keys = eye.data.shape_keys.key_blocks
    assert list(keys.keys()) == ["Basis", "blink", "height"]
    keys["blink"].value = 1
    keys["height"].value = 0.5
    bpy.context.view_layer.update()
    vs = points(eye)
    near([max(v[i] for v in vs) - min(v[i] for v in vs) for i in range(3)], (1, 1.5, 0.2))
    print("ok named shapes")


with TemporaryDirectory() as work:
    folder = Path(work)
    static(folder)
    texture(folder)
    instances(folder)
    camera_motion(folder)
    shapes(folder)
    animation(folder, "motion", "m=box(1,2,3) | move(2,0,0) | rot(10*t,180*t,360*t) | move(0,t,t*2)")
    rig = '''rig = skeleton([("upper",(0,0,0),(0,0,1)), ("lower",(0,0,1),(0,0,2),"upper")])
p = pose(rig, lower=90*t, upper=(0,0,30*t),move=(t,0,0))
arm = cyl(0.15, 2, z0=0, segs=16) | bind(p)
hand = box(0.3) | move(0,0,2) | bind(p,"lower")'''
    posed(folder, rig)
    animation(folder, "rig", rig)
    animation(folder, "skin_and_shape", rig.replace("box(0.3)", "box(0.3,0.3+t,0.3)"))
    animation(folder, "deform", "strip=join(box(1),box(1) | move(2,0,t))")
    # A track may look rigid for the first half, then start deforming.
    animation(folder, "late_deform", '''x=join(box(1),box(1) | move(2,0,max(0,t-0.5)))
  | rot(0,0,t*120) | move(0,t,0) | pivot((1,2,-1))
group("a/b",["x"],pivot=(3,4,0))''')
    character(folder)
