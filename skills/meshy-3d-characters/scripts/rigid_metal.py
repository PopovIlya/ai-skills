"""Rigid metal zones for a unit GLB (task #35): selects the vertices of armour plates and makes them follow one bone.

Zone data lives in art/models/metal-zones/<unit>.json (one file per unit) (format: docs/decisions/0066-rigid-metal-zones.md). This module is imported by
rig_variant.py (--zones) and by the checks; the selection part is plain numpy so it also runs outside Blender.

select_zones(rest_pos, edges, weights, zones) -> {zone name: (owner bone, {vertex: rigid fraction 0..1})}
  zone  = {"name", "bone", "box": {"min": [x,y,z], "max": [x,y,z]}, "source_bones": [...], "min_weight": w, "mirror": bool,
           "rings": n}
  A vertex belongs to a zone when it lies in the box (model rest coordinates, metres) and the summed original weight of the
  source bones (all bones when the list is empty) is >= min_weight. With "mirror" the zone is also built for the other body
  side: x of the box is negated, "Left"/"Right" in the bone names are swapped (the box is given for the Left, +x, side).
  "exclude_bones" (name prefixes, e.g. "mixamorig:LeftHand" = hand and fingers) keeps out vertices whose original weight on
  those bones is > 0.3, so finger plates stay bendable. With "skip_skin" a vertex whose texture is mostly skin (green-grey, see vertex_skin_fraction) is left out: the box only
  has to enclose the plate, the plate/skin boundary comes from the texture. The first zone in the list wins a vertex. The n rings of vertices around a zone (mesh edges) get a rigid fraction
  1 - k/(n+1) (ring k) so the skin around the plate is not torn.
"""
import json


def side_swapped(name):
    return name.replace("Left", "\0").replace("Right", "Left").replace("\0", "Right")


def expand_mirror(zones):
    out = []
    for z in zones:
        out.append(z)
        if z.get("mirror"):
            b = z["box"]
            m = dict(z)
            m["name"] = side_swapped(z["name"]) if ("Left" in z["name"] or "Right" in z["name"]) else z["name"] + "_R"
            if m["name"] == z["name"]:
                m["name"] = z["name"] + "_R"
            m["bone"] = side_swapped(z["bone"])
            m["exclude_bones"] = [side_swapped(s) for s in z.get("exclude_bones", [])]
            m["source_bones"] = [side_swapped(s) for s in z.get("source_bones", [])]
            m["box"] = {"min": [-b["max"][0], b["min"][1], b["min"][2]], "max": [-b["min"][0], b["max"][1], b["max"][2]]}
            m["mirror"] = False
            out.append(m)
    return out


def select_zones(rest_pos, edges, weights, zones, skin=None):
    """Welds vertices that share a position first (UV seams split them in a GLB) so a plate never tears along a seam."""
    import numpy as np
    pos = np.asarray(rest_pos)
    _, first, inv = np.unique(np.round(pos / 1e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    wpos = pos[first]
    wskin = None
    if skin is not None:
        wskin = np.bincount(inv, weights=np.asarray(skin)) / np.bincount(inv)
    wedges = {(min(inv[a], inv[b]), max(inv[a], inv[b])) for a, b in edges if inv[a] != inv[b]}
    res = _select(wpos, wedges, [weights[i] for i in first], zones, wskin)
    return {n: (bone, {v: f for v in range(len(pos)) if (f := members.get(int(inv[v]))) is not None})
            for n, (bone, members) in res.items()}


def _select(rest_pos, edges, weights, zones, skin=None):
    """rest_pos: (n,3) array; edges: iterable of (a, b); weights: list (per vertex) of {bone: weight}; skin: (n,) skin fraction."""
    import numpy as np
    zones = expand_mirror(zones)
    n = len(rest_pos)
    owner = [-1] * n
    for zi, z in enumerate(zones):
        lo, hi = np.array(z["box"]["min"]), np.array(z["box"]["max"])
        src = set(z.get("source_bones", []))
        inside = np.all((rest_pos >= lo) & (rest_pos <= hi), axis=1)
        for v in np.nonzero(inside)[0]:
            if owner[v] >= 0:
                continue
            ex = z.get("exclude_bones")
            if ex and sum(w for b, w in weights[v].items() if b.startswith(tuple(ex))) > 0.3:
                continue
            if z.get("skip_skin") and skin is not None and skin[v] > 0.5:
                continue
            if src and sum(w for b, w in weights[v].items() if b in src) < z.get("min_weight", 0.5):
                continue
            owner[v] = zi
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    res = {}
    for zi, z in enumerate(zones):
        members = {v: 1.0 for v in range(n) if owner[v] == zi}
        frontier, rings = set(members), z.get("rings", 2)
        for k in range(1, rings + 1):
            nxt = set()
            for v in frontier:
                for u in adj[v]:
                    if owner[u] < 0 and u not in members:
                        nxt.add(u)
            for u in nxt:
                members[u] = 1.0 - k / (rings + 1)
            frontier = nxt
        res[z["name"]] = (z["bone"], members)
    return res


def apply_weights(weights, selection):
    """Returns new per-vertex weights: rigid fraction f on the owner bone, (1-f) of the original weights."""
    out = [dict(w) for w in weights]
    for name, (bone, members) in selection.items():
        for v, f in members.items():
            cur = out[v]
            new = {b: w * (1.0 - f) for b, w in cur.items()}
            new[bone] = new.get(bone, 0.0) + f
            out[v] = {b: w for b, w in new.items() if w > 1e-6}
    return out


def load(path, unit=None):
    """Zones of one unit: path = art/models/metal-zones/<unit>.json ({"unit", "model", "zones": [...]}); unit is ignored
    (kept for old callers; a file with a per-unit dict {"<unit>": {"zones": ...}} still works when unit is given)."""
    d = json.load(open(path))
    return d["zones"] if "zones" in d else d[unit]["zones"]


SKIN_RATIO = 0.9   # texel is skin when green/red >= this (rust and grey metal: 0.6-0.86, measured on brute_Image_0.jpg)


def vertex_skin_fraction(mesh_obj):
    """Fraction (0..1) of skin texture samples on the faces around each vertex (needs Blender: reads the base colour image)."""
    import bpy, numpy as np
    me = mesh_obj.data
    me.calc_loop_triangles()
    img = next(i for i in bpy.data.images if i.size[0] > 0)
    w, h = img.size
    tex = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    ul = me.uv_layers.active.data
    bary = [(1/3, 1/3, 1/3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.45, .45, .1), (.1, .45, .45), (.45, .1, .45)]
    hits = np.zeros(len(me.vertices)); cnt = np.zeros(len(me.vertices))
    for t in me.loop_triangles:
        uv = np.array([ul[l].uv[:] for l in t.loops])
        s = 0
        for b in bary:
            u, v = b[0] * uv[0] + b[1] * uv[1] + b[2] * uv[2]
            px = tex[min(h - 1, max(0, int(v * h))), min(w - 1, max(0, int(u * w)))]
            if px.max() > 0.08 and px[1] >= SKIN_RATIO * px[0]:
                s += 1
        for vi in t.vertices:
            hits[vi] += s / len(bary); cnt[vi] += 1
    return hits / np.maximum(cnt, 1)
