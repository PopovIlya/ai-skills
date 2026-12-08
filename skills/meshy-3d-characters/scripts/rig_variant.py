"""Builds a repaired unit GLB from the old good body rig and the new finger rig (task #35, methods 1 and 2).

Usage: python3 -I rig_variant.py -- m1|m2 OLD.glb NEW.glb OUT.glb [--tex 1024] [--thresh 0.01] [--zones art/models/metal-zones/brute.json] [--retarget world|local]
With --zones the metal zones of the unit are made rigid (rigid_metal.py) after the weights are built.
OLD.glb: the unit before the finger re-rig (28 bones, good joints, old clips). NEW.glb: the unit after it (finger bones,
all clips, shifted joints). Both must hold the same mesh (vertices are matched by position, so a re-meshed model also works).
  m1: old skeleton and old body weights; the Hand/finger bones and the weights of hand vertices come from NEW.
  m2: NEW skeleton with every body joint further than --thresh metres from the old one moved onto the old place (head and
      tail), extra leaf bones (Bone_NNN) removed; body weights transferred from OLD by nearest vertex, hand weights from NEW.
Clips (--retarget world, default: rotations by the world-space rest delta, see rigkit.retarget_action; local = the old
parent-relative rule): every clip of NEW (all names) is re-keyed for the result with the parent-relative rule of rerig_fingers.py. Clips
OLD also has are taken from OLD instead (no double correction); finger channels exist only where NEW keys them.
Method 3 (fresh Meshy rig with fingers): run rerig_fingers.py with OLD = the current unit GLB, e.g.
  python3 -I rerig_fingers.py -- godot/assets/models/brute.glb OUT.glb idle=meshy-rerig-base.glb on_edge=... [charge=...@0.76]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
import rigkit, rigid_metal
from mathutils import Matrix, Vector
from scipy.spatial import cKDTree

args = sys.argv[sys.argv.index("--") + 1:]
tex, thresh = 1024, 0.01
if "--tex" in args:
    i = args.index("--tex"); tex = int(args[i + 1]); del args[i:i + 2]
if "--thresh" in args:
    i = args.index("--thresh"); thresh = float(args[i + 1]); del args[i:i + 2]
zones_path = unit = None
retarget = "world"
if "--zones" in args:
    i = args.index("--zones"); zones_path = args[i + 1]; del args[i:i + 2]
if "--retarget" in args:
    i = args.index("--retarget"); retarget = args[i + 1]; del args[i:i + 2]
if "--unit" in args:
    i = args.index("--unit"); unit = args[i + 1]; del args[i:i + 2]
mode, old_path, new_path, out = args[:4]

bpy.ops.wm.read_factory_settings(use_empty=True)
old_mesh, old_arm, old_acts = rigkit.split_import(old_path)
new_mesh, new_arm, new_acts = rigkit.split_import(new_path)
old_rest, new_rest = rigkit.local_rest(old_arm), rigkit.local_rest(new_arm)
old_names = {a.name.split(".")[0] for a in old_acts}


def bone_data(arm):
    return {b.name: (b.head_local.copy(), b.tail_local.copy(), b.matrix_local.copy(), b.parent.name if b.parent else None)
            for b in arm.data.bones}


old_b, new_b = bone_data(old_arm), bone_data(new_arm)
is_hand = lambda n: rigkit.hand_side(n) is not None


def weights_of(mesh):
    names = {g.index: g.name for g in mesh.vertex_groups}
    return [[(names[g.group], g.weight) for g in v.groups] for v in mesh.data.vertices]


old_w, new_w = weights_of(old_mesh), weights_of(new_mesh)
old_pos = np.array([v.co[:] for v in old_mesh.data.vertices])
new_pos = np.array([v.co[:] for v in new_mesh.data.vertices])
nearest = cKDTree(old_pos).query(new_pos)[1]

bpy.context.view_layer.objects.active = old_arm if mode == "m1" else new_arm
target = old_arm if mode == "m1" else new_arm
bpy.ops.object.mode_set(mode="EDIT")
eb = target.data.edit_bones
if mode == "m1":
    for n in [b.name for b in eb if is_hand(b.name)]:
        eb.remove(eb[n])
    todo = [n for n in new_b if is_hand(n)]
    depth = lambda n: 0 if new_b[n][3] is None else 1 + depth(new_b[n][3])
    for n in sorted(todo, key=depth):
        h, t, m, p = new_b[n]
        e = eb.new(n)
        e.head, e.tail = h, t
        e.matrix = m
        e.parent = eb[p]
    shifts = []
else:
    for n in [b.name for b in eb if b.name.startswith("Bone_")]:
        eb.remove(eb[n])
    shifts = []
    for n, (h, t, m, p) in old_b.items():
        if n not in new_b or is_hand(n):
            continue
        d = (new_b[n][0] - h).length
        if d > thresh:
            e = eb[n]
            e.head, e.tail = h, t
            shifts.append((n, d))
bpy.ops.object.mode_set(mode="OBJECT")
print("moved joints (m):", [(n, round(d, 3)) for n, d in shifts])
out_names = [b.name for b in target.data.bones]
out_roots = {b.name for b in target.data.bones if b.parent is None}

# Weights on the new mesh: hand vertices from NEW, the rest from OLD (nearest vertex).
mesh = new_mesh
mesh.parent = target
for m in mesh.modifiers:
    if m.type == "ARMATURE": m.object = target
mesh.matrix_parent_inverse = Matrix.Identity(4)
mesh.vertex_groups.clear()
groups = {n: mesh.vertex_groups.new(name=n) for n in out_names}
hand_verts = 0
for vi in range(len(new_w)):
    nw = new_w[vi]
    hand_sum = sum(w for n, w in nw if is_hand(n))
    if hand_sum > 0.5:
        src = nw; hand_verts += 1
    else:
        src = []
        for n, w in old_w[nearest[vi]]:
            if is_hand(n) and n != "mixamorig:" + rigkit.hand_side(n) + "Hand":  # old single finger tip -> the hand
                n = "mixamorig:" + rigkit.hand_side(n) + "Hand"
            src.append((n, w))
    acc = {}
    for n, w in src:
        if n in groups: acc[n] = acc.get(n, 0.0) + w
    tot = sum(acc.values())
    for n, w in acc.items():
        groups[n].add([vi], w / tot, "REPLACE")
print("hand vertices:", hand_verts, "of", len(new_w))

# Rigid metal: plate vertices follow one bone (zones: art/models/metal-zones/<unit>.json).
if zones_path:
    gname = {g.index: g.name for g in mesh.vertex_groups}
    cur = [{gname[g.group]: g.weight for g in v.groups if g.weight > 0} for v in mesh.data.vertices]
    sel = rigid_metal.select_zones(new_pos, [(e.vertices[0], e.vertices[1]) for e in mesh.data.edges], cur,
                                   rigid_metal.load(zones_path, unit), rigid_metal.vertex_skin_fraction(mesh))
    for name, (bone, members) in sel.items():
        print("zone", name, bone, "full", sum(1 for f in members.values() if f == 1.0), "ring", sum(1 for f in members.values() if f < 1.0))
    for vi, w in enumerate(rigid_metal.apply_weights(cur, sel)):
        if w == cur[vi]: continue
        for g in groups.values(): g.remove([vi])
        tot = sum(w.values())
        for n, x in w.items(): groups[n].add([vi], x / tot, "REPLACE")

# Clips.
keep = {}
for act in new_acts + old_acts:
    base = act.name.split(".")[0]
    from_old = act in old_acts
    if (act in new_acts and base in old_names) or (from_old and base not in old_names):
        continue
    src_rest = old_rest if from_old else new_rest
    if from_old or retarget == "local":
        kept, dropped = rigkit.retarget_action(act, src_rest, rigkit.local_rest(target), out_roots)
    else:
        kept, dropped = rigkit.retarget_action(act, src_rest, rigkit.local_rest(target), out_roots,
                                               {n: v[2] for n, v in new_b.items()}, {b.name: b.matrix_local.copy() for b in target.data.bones})
    if dropped: print("clip", base, "dropped channels of", sorted(dropped))
    keep[base] = act
for a in list(bpy.data.actions):
    if a not in keep.values(): bpy.data.actions.remove(a)
for o in list(bpy.data.objects):
    if o is not target and o is not mesh: bpy.data.objects.remove(o, do_unlink=True)
rigkit.export_unit(target, keep, out, tex)
