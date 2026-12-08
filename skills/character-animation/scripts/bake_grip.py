"""A1 of the grip probe (grip-3, task T3): bakes the grip of the reference weapon of each weapon class into new clips of a fighter glb.

Usage:  python3 tools/art/blender/bake_grip.py [UNIT ...] [--clips idle,walk,...] [--models DIR] [--out DIR]
  Without units: every fighter of data/loadouts.json. For each fighter and each class of its "classes" the clips <role>@<class> are added to
  <models>/<unit>.glb (rewritten in place, or into --out). The clips the glb already has are NOT changed (checked after the export), the weapon is
  NOT put into the glb (it stays a separate model). Clips <x>@<class> of an earlier run are replaced. The JPEG fix (tools/art/fix_glb_jpeg.py)
  runs at the end. Needs bpy 5.3 as a module.

What is baked, on every frame of the source clip (idle, walk, attack, hit, on_edge, block [or duel_block], charge, charged_fire - those the unit has):
  1. The reference weapon of the class (the first weapon of the unit's loadouts.json rows with that class) rides on the lead (right) hand: its grip
     frame lands on the fist frame of the rig (grip_frame.py, the same formula as godot/scripts/Grip/GripFrame.cs).
  2. The lead wrist is limited to the class "wrist" (flex / dev, degrees) against the forearm; the twist of the clip is kept.
  3. hands "both": the second arm is solved by two-bone IK (the clip's shoulder; arm and forearm bones are rewritten) so that the left fist lands on
     the "foregrip" frame of the reference weapon (hollow on the point, K along its axis, F along its front), the wrist of that hand limited too.
     The elbow pole comes from the clip's elbow, blended into the class "pole" when the clip's arm is nearly straight, smoothed over time, never
     pointing into the body. A target beyond the reach is clamped: the hand stays short of the foregrip (the gap is printed).
  4. hands "right+shield": the shield is worn on the forearm (the "mount" of weapons.json): the left wrist is made straight along the forearm and the hand
     is ROLLED about the forearm so that the shield stands upright (its up, arm x face, towards the up of the figure) with its face outwards and forward;
     the fist is on the handle, the forearm lies on the back of the shield (the strap mark is on its middle). The wrist limit of the class "shield" is not used.
  5. Fingers: the pose of the class ("poses" of weapons.json) as the rotation of the phalanges (angles of godot/scripts/Scenery/FingerGrip.cs).
  The result is the rotation keys of the touched bones, written into a copy of the clip; every other channel stays as in the source clip.
Not baked: death and the menu clips (duel_*, rest_*). Each clip runs two passes, so the elbow smoothing starts from the state of the clip's end.

RESULTS (last run):
  Run on the probe (3 fighters, 22 baked clips, ~9 s of bpy per fighter, i.e. ~10 s per fighter and class):
    shieldbearer  clips before 16 -> after 22 (+idle/walk/attack/hit/on_edge/block @one_hand_shield; block baked from duel_block);
                  1882 -> 2213 KB (+332 KB); old clips identical (max rotation difference 0.00000)
    shooter       10 -> 18 (+idle/walk/attack/hit/on_edge/block/charge/charged_fire @rifle); 1621 -> 2170 KB (+549 KB)
    brute         20 -> 28 (+the same 8 @heavy_two_hand); 2374 -> 2931 KB (+557 KB)
  Lengths of every new clip equal those of its source clip (idle 1.67 s, walk 1.00, hit 1.62, on_edge 7.83, block 3.46, attack 1.50 / 4.00 / 1.79,
  charge 5.00 / 1.46, charged_fire 5.00 / 7.67 s). Total +1.44 MB for 22 clips (~65 KB per clip).
  Per-clip statistics are printed by the run: wrist_clip_deg (largest swing of the clip's wrist beyond the class limit before the clamp),
  gap_m (how far the left fist stays from the foregrip after IK, skeleton units, see the figure heights below), carry_m (how far the lead hand was carried).
  Figure height is measured like the client does it (bounds of the skinned mesh, skeleton units: shieldbearer 0.889, shooter 0.951, brute 0.846;
  the glTF importer's 2.0-high "Icosphere" bone shape must not be measured - the first version did, and made every weapon 2.3x too big).
  Arm shoulder->wrist 0.244 (shooter, 0.26 of the height), 0.339 (brute, 0.40); grip->foregrip: marksman-rifle 0.261 (0.27 of the height),
  launcher 0.173, scrap-cleaver 0.100, barrier-beam 0.086. After the fix gap_m (left fist short of the foregrip) is <= 0.07 m in all clips
  (shooter: 0.000-0.069, brute: 0.000-0.014); the lead hand is carried by up to 0.41 m (shooter charged_fire) / 0.26 m (brute) towards the foregrip.
  Godot renames "@" of an animation to "_" on import ("idle@rifle" -> "idle_rifle"); UnitToken.Resolve tries both spellings.
"""
import json
import os
import subprocess
import sys
import time
from math import acos, atan2, cos, degrees, radians, sin

import bpy
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grip_frame import _find_bone, frame_from_points, weapon_grip  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ROLES = ["idle", "walk", "attack", "hit", "on_edge", "block", "charge", "charged_fire"]
SOURCE_OF = {"block": ["block", "duel_block"]}
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
# Degrees of the phalanges 1..3 at full curl per finger (godot/scripts/Scenery/FingerGrip.cs).
ANGLES = [[25, 40, 30], [62, 74, 50], [66, 78, 52], [70, 80, 52], [74, 82, 52]]
FORWARD, UP, LEFT = Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0))  # figure axes in Blender space (glTF +Z is Blender -Y)
SHIELD_OUT, SHIELD_UPRIGHT, SHIELD_BACK = 0.7, 0.25, 1.5   # the face of the shield looks forward and this much outwards; weight of the shield being upright; penalty of a face looking behind the chest
POSE_BONES = ["Spine2", "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]


def g2b(v):  # glTF (x, y, z) -> Blender (x, -z, y)
    return Vector((v[0], -v[2], v[1]))


def rot3(m):
    return m.to_quaternion().to_matrix()


def rot_between(a, b):
    return a.normalized().rotation_difference(b.normalized()).to_matrix()


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


class Rig:
    """Bones of one armature: rest data and the fist frames (armature space, Blender axes)."""

    def __init__(self, arm):
        self.arm = arm
        bones = list(arm.data.bones)
        self.b = {}
        for side in ("Right", "Left"):
            for key in ("Shoulder", "Arm", "ForeArm", "Hand", "HandMiddle1", "HandMiddle2", "HandPinky1", "HandIndex1"):
                self.b[side + key] = _find_bone(bones, side + key)
            for f in FINGERS:
                for j in range(1, 5):
                    self.b[f"{side}Hand{f}{j}"] = _find_bone(bones, f"{side}Hand{f}{j}")
        for key in ("Head", "Hips", "Spine2"):
            self.b[key] = _find_bone(bones, key)
        self.rest = {k: bn.matrix_local.copy() for k, bn in self.b.items() if bn}
        self.fist = {s: self.fist_frame(s) for s in ("Right", "Left")}
        # Figure height in skeleton units, like the client (bounds of the skinned mesh, soles to crown). Only the meshes with an armature modifier
        # count: the glTF importer also creates a 2.0-high "Icosphere" (bone display shape) that must not be measured.
        zs = [(o.matrix_world @ vv.co).z for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)
              for vv in o.data.vertices]
        self.figure = max(zs) - min(zs)

    def head(self, key):
        return self.rest[key].translation.copy()

    def fist_frame(self, side):
        pts = [self.head(side + n) for n in ("Hand", "HandMiddle1", "HandMiddle2", "HandPinky1", "HandIndex1")]
        up = (self.head("Head") - self.head("Hips")).normalized()
        fr = frame_from_points(*[tuple(p) for p in pts], up=tuple(up))
        return {k: Vector(v) for k, v in fr.items()}

    def rel3(self, key):
        """Rotation part of the rest transform of the bone relative to its parent."""
        bn = self.b[key]
        return (bn.parent.matrix_local.inverted() @ bn.matrix_local).to_3x3()

    def name(self, key):
        return self.b[key].name


class Placement:
    """A marked weapon on a hand: model space -> armature space at rest (the formula of FistFrame.Place in C#)."""

    def __init__(self, rig, defn, side):
        fr = rig.fist[side]
        g = weapon_grip(defn)
        self.defn = defn
        self.scale = defn["length"] / 1.8 * rig.figure
        front, axis = g2b(g["front"]), g2b(g["axis"])
        wb = Matrix((front, axis, front.cross(axis))).transposed()   # columns front, axis, front x axis (not orthonormalised, as in C#)
        fb = Matrix((fr["F"], fr["K"], fr["F"].cross(fr["K"]))).transposed()
        self.R = fb @ wb.transposed()
        self.at, self.H, self.front = g2b(g["at"]), fr["H"], front

    def point(self, p):
        return self.H + self.R @ ((g2b(p) - self.at) * self.scale)

    def dir(self, d):
        return (self.R @ g2b(d)).normalized()


class Baker:
    def __init__(self, rig, wdata, cls_id, ref, offhand):
        self.rig, self.w, self.cls_id = rig, wdata, cls_id
        self.cls = wdata["classes"][cls_id]
        self.hands = self.cls["hands"]
        self.ref = Placement(rig, ref, "Right")
        self.fg = ref.get("foregrip")
        self.shield = Placement(rig, offhand, "Left") if offhand else None
        if self.shield:
            # The strap mark must lie on the middle of the forearm (rest pose): report how far it is, in metres of a 1.8 m figure.
            mid = (rig.head("LeftForeArm") + rig.head("LeftHand")) / 2
            miss = (self.shield.point(offhand["mount"]["strap"]) - mid).length / rig.figure * 1.8
            print(f"[shield] {offhand['model']}: strap is {miss * 1000:.0f} mm from the middle of the forearm")
        self.shield_wrist = wdata["classes"][offhand["class"]]["wrist"] if offhand else None
        self.finger_axes = {s: self.make_finger_axes(s) for s in ("Right", "Left")}
        self.pole = self.cls.get("pole", {}).get("left")
        self.pole_state = None
        self.twist_state = None
        self.stats = {}

    def stat(self, key, v):
        self.stats[key] = max(self.stats.get(key, 0.0), v)

    # fingers: the bend axes of FingerGrip.Setup, from the rest pose
    def make_finger_axes(self, side):
        rig = self.rig
        sgn = 1.0 if side == "Right" else -1.0
        h = lambda f, j: rig.head(f"{side}Hand{f}{j}")
        knuckles = (h("Index", 1) - h("Pinky", 1)).normalized()
        out = {}
        for fi, f in enumerate(FINGERS):
            d = (h(f, 4) - h(f, 1)).normalized()
            src = (h("Middle", 4) - h("Middle", 1)).normalized() if f == "Thumb" else d
            palm = src.cross(knuckles).normalized() * sgn
            axis = d.cross(palm).normalized()
            for j in range(3):
                bn = rig.b[f"{side}Hand{f}{j + 1}"]
                out[(f, j)] = (bn.name, bn.matrix_local.to_3x3().inverted() @ axis, ANGLES[fi][j])
        return out

    def fingers(self, side, pose_name, qb, out):
        coef = self.w["poses"][pose_name]
        for (f, j), (bname, axis, deg) in self.finger_axes[side].items():
            c = coef[FINGERS.index(f)]
            out[bname] = qb[bname] @ Quaternion(axis, radians(deg * c))

    # wrist
    def axes_local(self, side):
        fr, m3 = self.rig.fist[side], self.rig.rest[side + "Hand"].to_3x3().inverted()
        return m3 @ fr["K"], m3 @ fr["P"], m3 @ fr["F"]

    def decompose(self, side, r_rel, r_abs, flex, dev):
        """Hand rotation against the forearm frame r_rel -> (clamped swing quaternion, twist quaternion, twist degrees about F)."""
        kl, pl, fl = self.axes_local(side)
        q = (r_rel.inverted() @ r_abs).to_quaternion()
        v = Vector((q.x, q.y, q.z))
        proj = fl * v.dot(fl)
        tw = Quaternion((q.w, proj.x, proj.y, proj.z))
        tw = tw.normalized() if tw.magnitude > 1e-9 else Quaternion()
        sw = q @ tw.inverted()
        ax, ang = sw.to_axis_angle()
        rv = ax * ang
        a, b = degrees(rv.dot(kl)), degrees(rv.dot(pl))
        self.stat("wrist_clip_deg", max(abs(a), abs(b)))
        a, b = max(-flex, min(flex, a)), max(-dev, min(dev, b))
        r2 = kl * radians(a) + pl * radians(b)
        sw2 = Quaternion(r2.normalized(), r2.length) if r2.length > 1e-9 else Quaternion()
        tdeg = degrees(2 * atan2(v.dot(fl), q.w))
        tdeg = (tdeg + 180) % 360 - 180
        return sw2, tw, tdeg, fl

    def clamp(self, side, r_rel, r_abs, wrist):
        sw, tw, _, _ = self.decompose(side, r_rel, r_abs, wrist["flex"], wrist["dev"])
        return r_rel @ (sw @ tw).to_matrix()

    # one frame
    def frame(self, mats, qb):
        rig, out = self.rig, {}
        n = rig.name
        torso_r = rot3(mats["Spine2"]) @ rot3(rig.rest["Spine2"]).inverted()
        t_fwd, t_left = torso_r @ FORWARD, torso_r @ LEFT
        # lead hand
        r_rel = rot3(mats["RightForeArm"]) @ rig.rel3("RightHand")
        rh = self.clamp("Right", r_rel, rot3(mats["RightHand"]), self.cls["wrist"])
        out[n("RightHand")] = (r_rel.inverted() @ rh).to_quaternion()
        if "right" in self.cls["pose"]: self.fingers("Right", self.cls["pose"]["right"], qb, out)

        if self.hands == "both" and self.fg:
            fl_ = rig.fist["Left"]
            bf = Matrix((fl_["F"], fl_["K"], fl_["F"].cross(fl_["K"]))).transposed()
            rest_r = rot3(rig.rest["RightHand"])
            off_r = rig.fist["Right"]["H"] - rig.head("RightHand")
            pole_l = torso_r @ g2b(self.pole) if self.pole else Vector((0, 0, -1))
            pole_r = torso_r @ g2b((-self.pole[0], self.pole[1], self.pole[2])) if self.pole else Vector((0, 0, -1))
            h_clip = mats["RightHand"].translation + (rh @ rest_r.inverted()) @ off_r
            delta = Vector((0, 0, 0))
            rres = (rot3(mats["RightArm"]), rot3(mats["RightForeArm"]), rh)
            for it in range(4):
                wr = rres[2] @ rest_r.inverted()                      # rest -> posed rotation of the weapon
                hr = h_clip + delta                                    # where the grip hollow of the lead hand is now
                pt = hr + wr @ (self.ref.point(self.fg["at"]) - rig.fist["Right"]["H"])
                ft = (wr @ self.ref.dir(self.fg["front"])).normalized()
                kt = wr @ self.ref.dir(self.fg["axis"])
                kt = (kt - ft * kt.dot(ft)).normalized()
                tb = Matrix((ft, kt, ft.cross(kt))).transposed()
                r_hand_l = tb @ bf.inverted() @ rot3(rig.rest["LeftHand"])
                lres = self.solve_arm("Left", mats, pt, r_hand_l, pole_l, -t_left, self.cls["wrist"])
                gap_v = lres[3]
                if gap_v.length < 0.004 or it == 3: break
                # the left hand cannot reach the foregrip: carry the weapon (the lead hand) towards the reachable point
                delta = delta + gap_v
                if delta.length > 0.45: delta = delta.normalized() * 0.45
                rres = self.solve_arm("Right", mats, h_clip + delta, rh, pole_r, t_left, self.cls["wrist"])[:3]
            self.stat("gap_m", lres[3].length)
            self.stat("carry_m", delta.length)
            ra, rf, rhl = lres[:3]
            for side, (a_, f_, h_) in (("Right", rres), ("Left", (ra, rf, rhl))):
                sh = rot3(mats[side + "Shoulder"])
                out[n(side + "Arm")] = ((sh @ rig.rel3(side + "Arm")).inverted() @ a_).to_quaternion()
                out[n(side + "ForeArm")] = ((a_ @ rig.rel3(side + "ForeArm")).inverted() @ f_).to_quaternion()
                out[n(side + "Hand")] = ((f_ @ rig.rel3(side + "Hand")).inverted() @ h_).to_quaternion()
            if "left" in self.cls["pose"]: self.fingers("Left", self.cls["pose"]["left"], qb, out)
        elif self.hands == "right+shield" and self.shield:
            # The shield is worn on the forearm (the mount of weapons.json): the wrist is straight, the hand is only rolled about the forearm.
            # The roll puts the shield upright (its up, arm x face, towards the up of the figure) with its face outwards and forward.
            r_rel = rot3(mats["LeftForeArm"]) @ rig.rel3("LeftHand")           # the hand straight on the forearm
            along = (mats["LeftHand"].translation - mats["LeftForeArm"].translation).normalized()
            m = self.shield.defn["mount"]
            face0 = (r_rel @ rot3(rig.rest["LeftHand"]).inverted() @ self.shield.dir(m["face"])).normalized()
            arm0 = (r_rel @ rot3(rig.rest["LeftHand"]).inverted() @ self.shield.dir(m["arm"])).normalized()
            target = (t_fwd + t_left * SHIELD_OUT).normalized()
            best, bcost = 0, 1e9
            for phi in range(-180, 181, 5):
                rot = Matrix.Rotation(radians(phi), 3, along)
                face, arm = rot @ face0, rot @ arm0
                upright = arm.cross(face).dot(UP)
                # a small pull to the roll of the last frame, so two almost equal rolls never make the shield flip (as GripRuntime.ShieldHand)
                pull = abs((phi - self.twist_state + 180) % 360 - 180) if self.twist_state is not None else abs(phi)
                cost = -(face.dot(target) + SHIELD_UPRIGHT * upright) + SHIELD_BACK * max(0.0, -face.dot(t_fwd)) + 0.003 * pull
                if cost < bcost: best, bcost = phi, cost
            if self.twist_state is not None:
                d = (best - self.twist_state + 180) % 360 - 180
                best = self.twist_state + max(-20, min(20, d))
            self.twist_state = best
            rl = Matrix.Rotation(radians(best), 3, along) @ r_rel
            out[n("LeftHand")] = (r_rel.inverted() @ rl).to_quaternion()
            if "left" in self.cls["pose"]: self.fingers("Left", self.cls["pose"]["left"], qb, out)
        return out

    def solve_arm(self, side, mats, h_target, r_hand, pole_class, t_out, wrist):
        """Two-bone IK of one arm: the hollow of the fist to h_target with the hand rotation r_hand (then limited by the wrist). t_out = the
        lateral direction away from the body. Returns (arm rotation, forearm rotation, hand rotation, hollow reached minus h_target)."""
        rig = self.rig
        S = lambda k: side + k
        s = mats[S("Arm")].translation.copy()
        e_clip, w_clip = mats[S("ForeArm")].translation.copy(), mats[S("Hand")].translation.copy()
        l1 = (rig.head(S("ForeArm")) - rig.head(S("Arm"))).length
        l2 = (rig.head(S("Hand")) - rig.head(S("ForeArm"))).length
        off = rig.fist[side]["H"] - rig.head(S("Hand"))
        m3 = rot3(rig.rest[S("Hand")])
        arm_c, fore_c = rot3(mats[S("Arm")]), rot3(mats[S("ForeArm")])
        rel_h = rig.rel3(S("Hand"))
        key = side
        p = None
        for _ in range(4):
            w_t = h_target - (r_hand @ m3.inverted()) @ off
            d = w_t - s
            dist = d.length
            dn = d.normalized()
            dist_c = max(abs(l1 - l2) * 1.002 + 1e-4, min((l1 + l2) * 0.998, dist))
            ec = e_clip - s
            perp = ec - dn * ec.dot(dn)
            wp = 1.0 - smoothstep(0.05, 0.15, perp.length / l1)
            pc = pole_class - dn * pole_class.dot(dn)
            pc = pc.normalized() if pc.length > 1e-6 else Vector((0, 0, -1))
            pcl = perp.normalized() if perp.length > 1e-6 else pc
            p = pcl * (1 - wp) + pc * wp
            lat = p.dot(t_out)
            if lat < 0: p = p - t_out * lat                      # not into the body
            p = p - dn * p.dot(dn)
            p = p.normalized() if p.length > 1e-6 else pc
            prev = self.pole_state.get(key) if isinstance(self.pole_state, dict) else None
            if prev is not None:
                q = prev.rotation_difference(p)
                if q.angle > radians(72):
                    p = Quaternion().slerp(q, radians(72) / q.angle) @ prev
                    p = (p - dn * p.dot(dn)).normalized()
            a = acos(max(-1.0, min(1.0, (l1 * l1 + dist_c * dist_c - l2 * l2) / (2 * l1 * dist_c))))
            e = s + dn * (l1 * cos(a)) + p * (l1 * sin(a))
            w = s + dn * dist_c
            ra = rot_between(e_clip - s, e - s) @ arm_c
            rf = rot_between(w_clip - e_clip, w - e) @ fore_c
            r_hand = self.clamp(side, rf @ rel_h, r_hand, wrist)
        if not isinstance(self.pole_state, dict): self.pole_state = {}
        self.pole_state[key] = p.copy()
        h_real = w + (r_hand @ m3.inverted()) @ off
        return ra, rf, r_hand, h_real - h_target


# ---- unit -----------------------------------------------------------------------------------------------------------------------------


def read_pose(arm, rig):
    mats = {k: arm.pose.bones[rig.name(k)].matrix.copy() for k in POSE_BONES}
    qb = {pb.name: pb.rotation_quaternion.copy() for pb in arm.pose.bones}
    return mats, qb


def bake_clip(arm, rig, baker, src, new_name):
    arm.animation_data.action = src
    f0, f1 = int(round(src.frame_range[0])), int(round(src.frame_range[1]))
    frames = list(range(f0, f1 + 1))
    baker.pole_state = baker.twist_state = None
    baker.stats = {}
    result = {}
    for pas in (0, 1):
        for f in frames:
            bpy.context.scene.frame_set(f)
            mats, qb = read_pose(arm, rig)
            res = baker.frame(mats, qb)
            if pas == 1: result[f] = res
    stats = dict(baker.stats)
    new = src.copy()
    new.name = new_name
    new.use_fake_user = True
    arm.animation_data.action = new
    if arm.animation_data.action_slot is None and len(new.slots): arm.animation_data.action_slot = new.slots[0]
    last = {}
    for f in frames:
        for bname, q in result[f].items():
            q = q.copy()
            if bname in last and q.dot(last[bname]) < 0: q.negate()
            last[bname] = q
            pb = arm.pose.bones[bname]
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)
    arm.animation_data.action = None
    return new, stats, (f0, f1)


def snapshot(arm, names):
    snap = {}
    for n in names:
        a = bpy.data.actions[n]
        arm.animation_data.action = a
        f0, f1 = int(round(a.frame_range[0])), int(round(a.frame_range[1]))
        for f in sorted({f0, (f0 + f1) // 2, f1}):
            bpy.context.scene.frame_set(f)
            snap[(n, f)] = {pb.name: pb.rotation_quaternion.copy() for pb in arm.pose.bones}
    arm.animation_data.action = None
    return snap


def compare(snap_a, snap_b):
    worst = 0.0
    for k, ba in snap_a.items():
        for bn, q in ba.items():
            q2 = snap_b[k][bn]
            worst = max(worst, min((q - q2).magnitude, (q + q2).magnitude))
    return worst


def import_glb(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    arm.animation_data_create()
    arm.animation_data.action = None
    for t in list(arm.animation_data.nla_tracks): arm.animation_data.nla_tracks.remove(t)
    return arm


def clip_table(names=None):
    return {a.name: (round(a.frame_range[0]), round(a.frame_range[1]), (a.frame_range[1] - a.frame_range[0]) / 24.0)
            for a in sorted(bpy.data.actions, key=lambda a: a.name) if names is None or a.name in names}


def bake_unit(unit, args, wdata, loadouts):
    path = os.path.join(args["models"], unit + ".glb")
    out = os.path.join(args["out"], unit + ".glb") if args["out"] else path
    size0 = os.path.getsize(path)
    t0 = time.time()
    arm = import_glb(path)
    for a in [a for a in bpy.data.actions if "@" in a.name]: bpy.data.actions.remove(a)
    old = {a.name: a for a in bpy.data.actions}
    print(f"[bake] {unit}: clips before {len(old)}: " + ", ".join(f"{k} {v[2]:.2f}s" for k, v in clip_table().items()))
    rig = Rig(arm)
    snap0 = snapshot(arm, list(old))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in meshes: o.hide_viewport = True
    row = loadouts["units"][unit]
    added, report = {}, []
    for cls_id in row["classes"]:
        lv = next(l for l in row["levels"] if wdata["weapons"][l["weapon"]]["class"] == cls_id)
        ref = wdata["weapons"][lv["weapon"]]
        off = wdata["weapons"][lv["offhand"]] if lv.get("offhand") and wdata["classes"][cls_id]["hands"] == "right+shield" else None
        baker = Baker(rig, wdata, cls_id, ref, off)
        for role in ROLES:
            if args["clips"] and role not in args["clips"]: continue
            src = next((old[n] for n in SOURCE_OF.get(role, [role]) if n in old), None)
            if src is None: continue
            tc = time.time()
            new, stats, rng = bake_clip(arm, rig, baker, src, f"{role}@{cls_id}")
            added[new.name] = new
            report.append(f"  {new.name} <- {src.name}: frames {rng[0]}..{rng[1]}, {time.time() - tc:.1f}s, " +
                          ", ".join(f"{k} {v:.3f}" for k, v in stats.items()))
    for line in report: print("[bake]" + line)
    for o in meshes: o.hide_viewport = False
    # NLA tracks for the export, as add_clips.py does
    for name, act in {**old, **added}.items():
        act.use_fake_user = True
        tr = arm.animation_data.nla_tracks.new(); tr.name = name
        tr.strips.new(name, int(act.frame_range[0]), act)
        tr.mute = True
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_animations=True, export_nla_strips=True,
                              export_animation_mode="NLA_TRACKS", export_image_format="JPEG", export_jpeg_quality=85)
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "..", "fix_glb_jpeg.py"), out], check=True)
    secs = time.time() - t0
    # verify: the old clips of the written file are the old clips of the source
    arm2 = import_glb(out)
    names2 = {a.name: a for a in bpy.data.actions}
    table = clip_table()
    worst = compare(snap0, snapshot(arm2, list(old)))
    size1 = os.path.getsize(out)
    print(f"[bake] {unit}: clips after {len(names2)}: " + ", ".join(f"{k} {v[2]:.2f}s" for k, v in table.items()))
    print(f"[bake] {unit}: old clips kept: {all(n in names2 for n in old)}, max rotation difference of old clips {worst:.5f}; "
          f"file {size0 / 1024:.0f} -> {size1 / 1024:.0f} KB (+{(size1 - size0) / 1024:.0f} KB); {secs:.0f}s")


def main():
    argv = sys.argv[1:]
    if "--" in argv: argv = argv[argv.index("--") + 1:]
    args = {"models": os.path.join(ROOT, "godot", "assets", "models"), "out": None, "clips": None}
    units = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--models": args["models"] = argv[i + 1]; i += 1
        elif a == "--out": args["out"] = argv[i + 1]; i += 1
        elif a == "--clips": args["clips"] = argv[i + 1].split(","); i += 1
        else: units.append(a)
        i += 1
    wdata = json.load(open(os.path.join(ROOT, "godot", "assets", "models", "weapons.json")))
    loadouts = json.load(open(os.path.join(ROOT, "data", "loadouts.json")))
    if args["out"]: os.makedirs(args["out"], exist_ok=True)
    for unit in units or list(loadouts["units"]):
        bake_unit(unit, args, wdata, loadouts)


if __name__ == "__main__":
    main()
