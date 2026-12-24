"""Import generated FBX files into a temporary project with Godot's ufbx importer.

    BOB=$PWD/target/bob-fbx GODOT=godot python3 bench/fbx_godot.py
"""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-fbx")).resolve()
GODOT = os.environ.get("GODOT", "godot")

CHECK = '''extends SceneTree

func _initialize():
    var passed = true
    for name in ["assembly", "pip", "deform"]:
        var scene = load("res://" + name + ".fbx")
        if scene == null:
            quit(1)
            return
        var model = scene.instantiate()
        var meshes = model.find_children("*", "MeshInstance3D", true, false)
        var players = model.find_children("*", "AnimationPlayer", true, false)
        var rigs = model.find_children("*", "Skeleton3D", true, false)
        var clips = players[0].get_animation_list() if players else []
        var shapes = []
        for mesh in meshes:
            for i in range(mesh.get_blend_shape_count()):
                shapes.append(str(mesh.mesh.get_blend_shape_name(i)))
        var bones = rigs[0].get_bone_count() if rigs else 0
        print(name, " meshes ", meshes.size(), " clips ", clips, " bones ", bones, " shapes ", shapes)
        if name == "pip":
            passed = passed and meshes.size() == 10 and rigs.size() == 1 and bones == 58
            passed = passed and shapes.has("blink")
            for action in ["idle", "walk", "run", "jump", "turn", "attack"]:
                passed = passed and clips.has(action)
        elif name == "assembly":
            passed = passed and meshes.size() == 2 and meshes[0].mesh == meshes[1].mesh
            passed = passed and model.find_children("*", "Camera3D", true, false).size() == 1
            passed = passed and model.find_children("*", "OmniLight3D", true, false).size() == 1
        else:
            passed = passed and clips.has("clip") and shapes.size() == 4
        model.free()
    quit(0 if passed else 1)
'''


def verify(work):
    (work / "project.godot").write_text('config_version=5\n[application]\nconfig/name="FBX check"\n')
    (work / "verify.gd").write_text(CHECK)
    assembly = '''_part=box(1)
inst(_part, at=[(0,0,0),(2,0,0)])
camera((3,-4,2),(0,0,0))
light("point",at=(1,1,1),power=2)'''
    deform = "a=join(box(1),box(1) | move(2,0,t))\nrender(frames=4,fps=4)"
    character = (ROOT / "examples/game_character.pipe").read_text(encoding="utf-8")
    for name, script, args in [("assembly", assembly, ["--scene"]), ("pip", character, ["--shape", "blink=1"]),
                               ("deform", deform, [])]:
        subprocess.run([BOB, "eval", "-q", "--out", work / (name + ".fbx"), *args, "-"],
                       cwd=ROOT, input=script, text=True, timeout=180, check=True)
    for args in (["--import"], ["--script", "verify.gd"]):
        result = subprocess.run([GODOT, "--headless", "--path", work, *args], text=True,
                                capture_output=True, timeout=180)
        if result.returncode or "ERROR:" in result.stderr:
            raise SystemExit(result.stdout + result.stderr)
        if "--script" in args:
            print(result.stdout.strip())


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        verify(Path(work))
