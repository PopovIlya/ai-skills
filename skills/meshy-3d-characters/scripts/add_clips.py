"""Adds Meshy animation exports as extra clips to an existing unit GLB, keeping every clip it already has.

Usage: python3 -I add_clips.py -- UNIT.glb rest_sit=sit.glb [rest_look=look.glb ...]
UNIT.glb is rewritten in place (mesh, armature and the old clips stay as they are); each other file contributes only its
action, renamed to the clip name. All files must be exports of the same rigged character (same Mixamo skeleton).
The JPEG fix of tools/art/fix_glb_jpeg.py runs at the end (Godot 4.7 cannot read Blender's JPEGs).
"""
import os, subprocess, sys, bpy

args = sys.argv[sys.argv.index("--") + 1:]
unit, extra = args[0], [a.split("=", 1) for a in args[1:]]
bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.import_scene.gltf(filepath=unit)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
keep = {a.name: a for a in bpy.data.actions}
print("existing clips", sorted(keep))
for name, path in extra:
    before_o, before_a = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path)
    new_acts = [a for a in bpy.data.actions if a not in before_a]
    new_acts[0].name = name
    keep[name] = new_acts[0]
    for o in [o for o in bpy.data.objects if o not in before_o]: bpy.data.objects.remove(o, do_unlink=True)
for a in list(bpy.data.actions):
    if a not in keep.values(): bpy.data.actions.remove(a)

arm.animation_data_create()
arm.animation_data.action = None
for t in list(arm.animation_data.nla_tracks): arm.animation_data.nla_tracks.remove(t)
for name, act in keep.items():
    act.use_fake_user = True
    tr = arm.animation_data.nla_tracks.new(); tr.name = name
    tr.strips.new(name, int(act.frame_range[0]), act)
    tr.mute = True

bpy.ops.export_scene.gltf(filepath=unit, export_format="GLB", export_animations=True, export_nla_strips=True,
                          export_animation_mode="NLA_TRACKS", export_image_format="JPEG", export_jpeg_quality=85)
print("WROTE", unit, sorted(keep))
subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fix_glb_jpeg.py"), unit], check=True)
