"""Compares unit GLB variants with the old good one: joint shifts, clips and posed vertex positions.

Usage: python3 -I verify_rig.py -- OLD.glb VARIANT.glb [VARIANT.glb ...]
Prints, per variant: bone count, finger bones, clips (name:frames), joint shifts (cm) of Neck/Head/shoulders/feet/toes against
OLD, and the mean / max distance (cm) of skinned vertices from OLD's at a few frames of idle, walk, attack, hit
(non-hand vertices only; vertices matched by rest position).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
import rigkit
from scipy.spatial import cKDTree

paths = sys.argv[sys.argv.index("--") + 1:]
JOINTS = ["Neck", "Head", "LeftShoulder", "RightShoulder", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "Spine2"]
CLIPS = [("idle", [0, 20]), ("walk", [6, 12, 18]), ("attack", [10, 20, 30]), ("hit", [10, 20])]


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh, arm, acts = rigkit.split_import(path)
    return mesh, arm, {a.name.split(".")[0]: a for a in acts}


def posed(mesh, arm, act, frame):
    arm.animation_data_create()
    for t in list(arm.animation_data.nla_tracks): t.mute = True
    arm.animation_data.action = act
    bpy.context.scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m = ev.to_mesh()
    p = np.array([(mesh.matrix_world @ v.co)[:] for v in m.vertices])
    ev.to_mesh_clear()
    return p


def collect(path):
    mesh, arm, acts = load(path)
    heads = {b.name: np.array(b.head_local[:]) for b in arm.data.bones}
    rest = np.array([v.co[:] for v in mesh.data.vertices])
    hand_w = []
    names = {g.index: g.name for g in mesh.vertex_groups}
    for v in mesh.data.vertices:
        hand_w.append(sum(g.weight for g in v.groups if rigkit.hand_side(names[g.group])))
    res = {"bones": len(arm.data.bones), "fingers": sum(1 for b in arm.data.bones if "Hand" in b.name and b.name[-1].isdigit()),
           "clips": {n: int(a.frame_range[1]) for n, a in acts.items()}, "heads": heads, "rest": rest, "hand": np.array(hand_w), "pose": {}}
    for clip, frames in CLIPS:
        for f in frames:
            res["pose"][(clip, f)] = posed(mesh, arm, acts[clip], f)
    return res


old = collect(paths[0])
for p in paths[1:]:
    r = collect(p)
    print("==", p, "bones", r["bones"], "finger bones", r["fingers"])
    print("clips", r["clips"])
    print("clips equal to old for old names:", all(r["clips"].get(n) == v for n, v in old["clips"].items()), "new total", len(r["clips"]))
    print("joint shift vs old (cm):", {j: round(float(np.linalg.norm(r["heads"]["mixamorig:" + j] - old["heads"]["mixamorig:" + j])) * 100, 1)
                                       for j in JOINTS if "mixamorig:" + j in r["heads"]})
    idx = cKDTree(old["rest"]).query(r["rest"])[1]
    body = r["hand"] < 0.01
    for (clip, f), pose in r["pose"].items():
        d = np.linalg.norm(pose - old["pose"][(clip, f)][idx], axis=1)[body] * 100
        print(f"  {clip:7s} f{f:<3d} body vertices vs old: mean {d.mean():.2f} cm  max {d.max():.2f} cm")
