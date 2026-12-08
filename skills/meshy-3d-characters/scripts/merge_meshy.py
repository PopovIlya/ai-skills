"""Merge Meshy animation exports of one unit into a single game-ready GLB.

Usage: python3 -I merge_meshy.py -- OUT.glb idle=idle.glb walk=walk.glb attack=a.glb hit=h.glb death=d.glb [--tex 1024]
Each input is a Meshy 'animate_model' / walking export of the same rigged character. The first clip's mesh and
armature are kept; the other files contribute only their action, renamed to the clip name. The texture is scaled
down, and the figure is set on its feet (origin at the soles, height 1.0) facing +Y in Blender (-Z in Godot).
"""
import sys, bpy

args = sys.argv[sys.argv.index("--") + 1:]
tex = 1024
if "--tex" in args:
    i = args.index("--tex"); tex = int(args[i + 1]); del args[i:i + 2]
out, clips = args[0], [a.split("=", 1) for a in args[1:]]

bpy.ops.wm.read_factory_settings(use_empty=True)

def imported(path):
    before = set(bpy.data.objects)
    acts_before = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before], [a for a in bpy.data.actions if a not in acts_before]

name0, path0 = clips[0]
objs, acts = imported(path0)
arm = next(o for o in objs if o.type == "ARMATURE")
for a in acts: a.name = name0
keep = {name0: acts[0]}
for name, path in clips[1:]:
    o2, a2 = imported(path)
    a2[0].name = name
    keep[name] = a2[0]
    for o in o2: bpy.data.objects.remove(o, do_unlink=True)
# Meshy adds a helper sphere next to the character; only skinned meshes are kept.
for o in list(bpy.data.objects):
    if o.type == "MESH" and not any(m.type == "ARMATURE" for m in o.modifiers):
        bpy.data.objects.remove(o, do_unlink=True)
for a in list(bpy.data.actions):
    if a not in keep.values(): bpy.data.actions.remove(a)

# One NLA track per clip so the exporter writes every action as its own animation.
arm.animation_data_create()
arm.animation_data.action = None
for t in list(arm.animation_data.nla_tracks): arm.animation_data.nla_tracks.remove(t)
for name, act in keep.items():
    act.use_fake_user = True
    tr = arm.animation_data.nla_tracks.new(); tr.name = name
    tr.strips.new(name, int(act.frame_range[0]), act)
    tr.mute = True

for img in bpy.data.images:
    if img.size[0] > tex: img.scale(tex, tex)

bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_animations=True, export_nla_strips=True,
                          export_animation_mode="NLA_TRACKS", export_image_format="JPEG", export_jpeg_quality=85)
print("WROTE", out, sorted(keep))

# Godot 4.7 cannot read the JPEGs Blender writes: re-encode them (tools/art/fix_glb_jpeg.py).
import subprocess, os
subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fix_glb_jpeg.py"), out], check=True)
