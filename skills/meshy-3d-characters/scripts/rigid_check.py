"""Rigidity of metal zones: max change (mm) of pairwise vertex distances inside a zone over all frames of every clip.

Usage: python3 -I rigid_check.py -- art/models/metal-zones/UNIT.json REF.glb VARIANT.glb [VARIANT.glb ...]
Zone members (vertices with rigid fraction 1) are selected on REF.glb (the model before rigid metal; the same selection that
rig_variant.py --zones makes) and matched to each variant by rest position. 0 mm = the plate moves as one piece.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
import rigkit, rigid_metal
from scipy.spatial import cKDTree

zones_path, ref, *variants = sys.argv[sys.argv.index("--") + 1:]
STEP = 4


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh, arm, acts = rigkit.split_import(path)
    return mesh, arm, {a.name.split(".")[0]: a for a in acts}


def posed(mesh, arm, act, frame):
    arm.animation_data_create()
    for t in list(arm.animation_data.nla_tracks): t.mute = True
    arm.animation_data.action = act
    bpy.context.scene.frame_set(frame)
    ev = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = ev.to_mesh()
    p = np.array([v.co[:] for v in m.vertices])
    ev.to_mesh_clear()
    return p


mesh, arm, acts = load(ref)
names = {g.index: g.name for g in mesh.vertex_groups}
W = [{names[g.group]: g.weight for g in v.groups} for v in mesh.data.vertices]
rest = np.array([v.co[:] for v in mesh.data.vertices])
sel = rigid_metal.select_zones(rest, [(e.vertices[0], e.vertices[1]) for e in mesh.data.edges], W,
                               rigid_metal.load(zones_path), rigid_metal.vertex_skin_fraction(mesh))
members = {n: np.array([v for v, f in m.items() if f == 1.0]) for n, (b, m) in sel.items()}
rng = np.random.default_rng(1)
members = {n: (rng.choice(v, 160, replace=False) if len(v) > 160 else v) for n, v in members.items()}
rest_pts = {n: rest[v] for n, v in members.items()}

for path in [ref] + variants:
    mesh, arm, acts = load(path)
    rp = np.array([v.co[:] for v in mesh.data.vertices])
    idx = cKDTree(rp).query(np.vstack(list(rest_pts.values())))[1]
    off, ids = 0, {}
    for n, v in members.items():
        ids[n] = idx[off:off + len(v)]; off += len(v)
    worst = {n: 0.0 for n in ids}; worst_clip = {n: "" for n in ids}
    for clip, act in sorted(acts.items()):
        lo, hi = int(act.frame_range[0]), int(act.frame_range[1])
        for f in range(lo, hi + 1, STEP):
            p = posed(mesh, arm, act, f)
            for n, i in ids.items():
                d0 = np.linalg.norm(rp[i][:, None] - rp[i][None], axis=2)
                d1 = np.linalg.norm(p[i][:, None] - p[i][None], axis=2)
                m = np.abs(d1 - d0).max() * 1000
                if m > worst[n]: worst[n] = m; worst_clip[n] = clip
    print("==", path)
    for n in ids:
        print(f"  {n:16s} {len(ids[n]):4d} vertices  max pairwise distance change {worst[n]:7.1f} mm  (worst clip {worst_clip[n]})")
