"""Moves a unit GLB onto a new Meshy rig with finger bones, keeping every clip it already has.

Usage: python3 -I rerig_fingers.py -- OLD.glb OUT.glb BASE_NAME=base.glb [name=clip.glb ...] [--tex 1024]
BASE is an animate_model export (withSkin) of the character re-rigged with include_fingers: its mesh and armature become
the unit's, its action becomes clip BASE_NAME. Every clip of OLD.glb is carried over by bone name; because the two auto-rigs
do not have identical rest poses, each key is corrected so the bone ends up in the same parent-relative pose as before
(B_new = L_new^-1 * L_old * B_old). Finger bones are not keyed by old clips; the game closes the hand over them.
Extra name=clip.glb files (exports of the new rig) are added as they are; name=clip.glb@0.6 keeps only the clip from 60 %
of its length on (e.g. the held stance at the end of "Axe Stance", looped by the game). The JPEG fix runs at the end.
"""
import os, subprocess, sys, bpy
from mathutils import Matrix, Quaternion, Vector

args = sys.argv[sys.argv.index("--") + 1:]
tex = 1024
if "--tex" in args:
    i = args.index("--tex"); tex = int(args[i + 1]); del args[i:i + 2]
old_path, out = args[0], args[1]
clips = [a.split("=", 1) for a in args[2:]]

bpy.ops.wm.read_factory_settings(use_empty=True)


def imported(path):
    bo, ba = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in bo], [a for a in bpy.data.actions if a not in ba]


def fcurves(act):
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                yield from bag.fcurves


def local_rest(arm):
    out = {}
    for b in arm.data.bones:
        out[b.name] = (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local.copy()
    return out


old_objs, old_acts = imported(old_path)
old_arm = next(o for o in old_objs if o.type == "ARMATURE")
old_rest = local_rest(old_arm)
old_names = {a: a.name for a in old_acts}

base_name, base_path = clips[0]
objs, acts = imported(base_path)
arm = next(o for o in objs if o.type == "ARMATURE")
new_rest = local_rest(arm)
roots = {b.name for b in arm.data.bones if b.parent is None}
acts[0].name = base_name
keep = {base_name: acts[0]}

# Correct the old clips for the new rest pose, then drop the old figure.
for act in old_acts:
    name = old_names[act].split(".")[0]
    by_bone = {}
    for fc in fcurves(act):
        if not fc.data_path.startswith('pose.bones["'): continue
        bone = fc.data_path.split('"')[1]
        by_bone.setdefault((bone, fc.data_path.rsplit(".", 1)[1]), {})[fc.array_index] = fc
    for (bone, prop), curves in by_bone.items():
        if bone not in old_rest or bone not in new_rest: continue
        corr = new_rest[bone].inverted() @ old_rest[bone]
        if prop == "rotation_quaternion" and len(curves) == 4:
            cq = corr.to_quaternion()
            n = len(curves[0].keyframe_points)
            if any(len(curves[k].keyframe_points) != n for k in range(4)): continue
            for k in range(n):
                q = Quaternion([curves[j].keyframe_points[k].co[1] for j in range(4)])
                r = cq @ q
                for j in range(4):
                    kp = curves[j].keyframe_points[k]
                    d = r[j] - kp.co[1]
                    kp.co[1] = r[j]; kp.handle_left[1] += d; kp.handle_right[1] += d
        elif prop == "location" and len(curves) == 3:
            n = len(curves[0].keyframe_points)
            if any(len(curves[k].keyframe_points) != n for k in range(3)): continue
            for k in range(n):
                v = Vector([curves[j].keyframe_points[k].co[1] for j in range(3)])
                # The root keeps its place exactly; other bones keep the new rig's bone lengths (rotation only).
                r = corr @ v if bone in roots else corr.to_3x3() @ v
                for j in range(3):
                    kp = curves[j].keyframe_points[k]
                    d = r[j] - kp.co[1]
                    kp.co[1] = r[j]; kp.handle_left[1] += d; kp.handle_right[1] += d
    act.name = name
    keep[name] = act
for o in old_objs: bpy.data.objects.remove(o, do_unlink=True)

def trim(act, frac):
    f0, f1 = act.frame_range
    start = round(f0 + (f1 - f0) * frac)
    for fc in fcurves(act):
        for kp in [k for k in fc.keyframe_points if k.co[0] < start - 1e-3][::-1]: fc.keyframe_points.remove(kp)
        for kp in fc.keyframe_points:
            kp.co[0] -= start; kp.handle_left[0] -= start; kp.handle_right[0] -= start
    act.frame_range = (0, f1 - start)
    act.use_frame_range = True


for name, path in clips[1:]:
    frac = None
    if "@" in path: path, frac = path.rsplit("@", 1)
    o2, a2 = imported(path)
    if frac: trim(a2[0], float(frac))
    a2[0].name = name
    keep[name] = a2[0]
    for o in o2: bpy.data.objects.remove(o, do_unlink=True)

# Meshy adds a helper sphere next to the character; only skinned meshes are kept.
for o in list(bpy.data.objects):
    if o.type == "MESH" and not any(m.type == "ARMATURE" for m in o.modifiers):
        bpy.data.objects.remove(o, do_unlink=True)
for a in list(bpy.data.actions):
    if a not in keep.values(): bpy.data.actions.remove(a)
for name, a in keep.items(): a.name = name

arm.name = "Armature"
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
subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fix_glb_jpeg.py"), out], check=True)
