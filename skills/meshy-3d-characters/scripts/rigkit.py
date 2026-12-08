"""Shared helpers for the skeleton repair scripts (rig_variant.py, verify_rig.py). Not run on its own.

Import from a script started with `python3 -I`: sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rigkit
"""
import os, subprocess, sys, bpy
from mathutils import Matrix, Quaternion, Vector


def imported(path):
    bo, ba = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in bo], [a for a in bpy.data.actions if a not in ba]


def split_import(path):
    """Imports a unit GLB; returns (skinned mesh, armature, actions). The helper sphere Meshy adds is deleted."""
    objs, acts = imported(path)
    helpers = [o for o in objs if o.type == "MESH" and not any(m.type == "ARMATURE" for m in o.modifiers)]
    objs = [o for o in objs if o not in helpers]
    for o in helpers:
        bpy.data.objects.remove(o, do_unlink=True)
    mesh = next(o for o in objs if o.type == "MESH")
    arm = next(o for o in objs if o.type == "ARMATURE")
    return mesh, arm, acts


def fcurves(act):
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                yield from bag.fcurves


def local_rest(arm):
    """Parent-relative rest matrix of every bone (armature space for roots)."""
    out = {}
    for b in arm.data.bones:
        out[b.name] = (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local.copy()
    return out


def retarget_action(act, src_rest, dst_rest, dst_roots, src_world=None, dst_world=None):
    """Re-keys act (made for a skeleton with local rests src_rest) for a skeleton with local rests dst_rest.

    Every key keeps its parent-relative pose: B_dst = L_dst^-1 * L_src * B_src. Channels of bones the target does not have
    are dropped. Translation of non-root bones is rotated only (bone lengths of the target stay), roots keep their place.
    With src_world / dst_world (bone name -> world rest matrix) rotations are retargeted by the world-space rest delta instead:
    B_dst = Rd^-1 Rs B_src Rs^-1 Rd (Rs, Rd world rest rotations). The same motion of the mesh is kept even where the two skeletons'
    bones are oriented differently at rest (the plain rule above is exact only for equal bone orientations: otherwise the
    rest pose itself gets deformed, e.g. the head sinks into the chest).
    Returns (kept bones, dropped bones).
    """
    by_bone = {}
    for fc in fcurves(act):
        if not fc.data_path.startswith('pose.bones["'):
            continue
        bone = fc.data_path.split('"')[1]
        by_bone.setdefault((bone, fc.data_path.rsplit(".", 1)[1]), {})[fc.array_index] = fc
    dropped = set()
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in list(bag.fcurves):
                    if fc.data_path.startswith('pose.bones["'):
                        bone = fc.data_path.split('"')[1]
                        if bone not in dst_rest:
                            dropped.add(bone)
                            bag.fcurves.remove(fc)
    kept = set()
    for (bone, prop), curves in by_bone.items():
        if bone not in dst_rest or bone not in src_rest:
            continue
        corr = dst_rest[bone].inverted() @ src_rest[bone]
        kept.add(bone)
        if prop == "rotation_quaternion" and len(curves) == 4:
            cq = corr.to_quaternion()
            if src_world is not None:
                cw = (dst_world[bone].to_3x3().inverted() @ src_world[bone].to_3x3()).to_quaternion()
            n = len(curves[0].keyframe_points)
            if any(len(curves[k].keyframe_points) != n for k in range(4)):
                continue
            for k in range(n):
                q = Quaternion([curves[j].keyframe_points[k].co[1] for j in range(4)])
                r = (cw @ q @ cw.inverted()) if src_world is not None else (cq @ q)
                for j in range(4):
                    kp = curves[j].keyframe_points[k]
                    d = r[j] - kp.co[1]
                    kp.co[1] = r[j]; kp.handle_left[1] += d; kp.handle_right[1] += d
        elif prop == "location" and len(curves) == 3:
            n = len(curves[0].keyframe_points)
            if any(len(curves[k].keyframe_points) != n for k in range(3)):
                continue
            for k in range(n):
                v = Vector([curves[j].keyframe_points[k].co[1] for j in range(3)])
                r = corr @ v if bone in dst_roots else corr.to_3x3() @ v
                for j in range(3):
                    kp = curves[j].keyframe_points[k]
                    d = r[j] - kp.co[1]
                    kp.co[1] = r[j]; kp.handle_left[1] += d; kp.handle_right[1] += d
    return kept, dropped


def hand_side(name):
    """'Left'/'Right' for hand and finger bones (Hand, HandIndex1 ...), else None."""
    for side in ("Left", "Right"):
        if name.startswith("mixamorig:" + side + "Hand"):
            return side
    return None


def export_unit(arm, keep, out, tex=1024):
    """keep: {clip name: action}. Writes a GLB with one muted NLA track per clip, then applies the JPEG fix."""
    arm.name = "Armature"
    arm.animation_data_create()
    arm.animation_data.action = None
    for t in list(arm.animation_data.nla_tracks):
        arm.animation_data.nla_tracks.remove(t)
    for a in list(bpy.data.actions):
        if a not in keep.values():
            bpy.data.actions.remove(a)
    for name, act in keep.items():
        act.name = name
        act.use_fake_user = True
        tr = arm.animation_data.nla_tracks.new(); tr.name = name
        tr.strips.new(name, int(act.frame_range[0]), act)
        tr.mute = True
    for img in bpy.data.images:
        if img.size[0] > tex:
            img.scale(tex, tex)
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_animations=True, export_nla_strips=True,
                              export_animation_mode="NLA_TRACKS", export_image_format="JPEG", export_jpeg_quality=85)
    print("WROTE", out, sorted(keep))
    fix = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fix_glb_jpeg.py")
    subprocess.run([sys.executable, "-I", fix, out], check=True)

