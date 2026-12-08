"""Rest-pose renders of a unit GLB for marking metal zones (task #35). Software rasteriser, orthographic, no Godot needed.

Usage: python3 -I zone_preview.py -- UNIT.glb OUT_PREFIX [--zones art/models/metal-zones/UNIT.json] [--weights BONE_PREFIX]
                                      [--res 900] [--top 0.87]

Writes OUT_PREFIX-front|right|back|left.png (character at rest, z up, yellow ticks every 0.1 m on the left edge: read the
box coordinates of the zones file from them; front view: +x of the model = the unit's Left is on the viewer's right... see
below; ticks are model z in metres).
  default            the base-colour texture (see where the rust plates and skin are).
  --zones FILE       texture tinted with the zone colours (one hue per zone, brighter = more rigid, dark grey tint = ring around
                     a zone); the zone names with their hues are printed. Uses the same selection as rig_variant.py.
  --weights PREFIX   instead of the texture: heat map (black -> red -> yellow) of the summed skin weight of the bones whose name
                     starts with PREFIX, e.g. mixamorig:Spine2 or mixamorig:Head. Shows which bone a plate follows now.
Views: front = looking at the face (the unit's Left is on the viewer's right), back, right/left = from the unit's own side.
"""
import os, sys, json, colorsys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy, rigkit, rigid_metal
from PIL import Image, ImageDraw

args = sys.argv[sys.argv.index("--") + 1:]
glb, prefix = args[0], args[1]
opt = lambda k: args[args.index(k) + 1] if k in args else None
zones_path, wprefix, RES = opt("--zones"), opt("--weights"), int(opt("--res") or 900)
TOP = float(opt("--top") or 0.87)  # model z at the top edge of the picture (use 0.95 for tall units: head is cut at 0.87)

bpy.ops.wm.read_factory_settings(use_empty=True)
mesh, arm, acts = rigkit.split_import(glb)
me = mesh.data
me.calc_loop_triangles()
img = next(i for i in bpy.data.images if i.size[0] > 0)
W, H = img.size
tex = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3] ** (1 / 2.2)
P = np.array([v.co[:] for v in me.vertices])
ul = me.uv_layers.active.data
T = np.array([t.vertices[:] for t in me.loop_triangles])
UV = np.array([[ul[l].uv[:] for l in t.loops] for t in me.loop_triangles])
names = {g.index: g.name for g in mesh.vertex_groups}
Wt = [{names[g.group]: g.weight for g in v.groups} for v in me.vertices]
vcol, tint = None, 0.0
if zones_path:
    sk = rigid_metal.vertex_skin_fraction(mesh)
    sel = rigid_metal.select_zones(P, [(e.vertices[0], e.vertices[1]) for e in me.edges], Wt, rigid_metal.load(zones_path), sk)
    vcol = np.zeros((len(P), 3), np.float32) - 1
    for i, (n, (b, mem)) in enumerate(sel.items()):
        hue = np.array(colorsys.hsv_to_rgb((i * 0.137) % 1, 0.9, 1.0))
        print(f"zone {n:14s} hue {i * 0.137 % 1:.2f}  rgb {np.round(hue * 255).astype(int).tolist()}  bone {b}  full {sum(f == 1 for f in mem.values())} ring {sum(f < 1 for f in mem.values())}")
        for v, f in mem.items():
            vcol[v] = hue * f + (1 - f) * 0.3
    tint = 0.65
elif wprefix:
    w = np.array([sum(x for b, x in d.items() if b.startswith(wprefix)) for d in Wt])
    vcol = np.stack([np.clip(w * 2, 0, 1), np.clip(w * 2 - 1, 0, 1), np.zeros_like(w)], 1).astype(np.float32)
    tint = 1.0


def raster(view):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    u, dep = {"front": (x, y), "back": (-x, -y), "right": (y, x)}.get(view, (-y, -x))
    sc = RES / 0.9
    px, py = (u - u.min() + 0.02) * sc, (TOP - z) * sc
    w = int((u.max() - u.min() + 0.04) * sc) + 1
    im = np.full((RES, w, 3), 0.3, np.float32)
    zb = np.full((RES, w), 1e9, np.float32)
    for k, t in enumerate(T):
        X, Y, D = px[t], py[t], dep[t]
        x0, x1 = int(max(0, X.min())), int(min(w - 1, X.max() + 1))
        y0, y1 = int(max(0, Y.min())), int(min(RES - 1, Y.max() + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        d = (Y[1] - Y[2]) * (X[0] - X[2]) + (X[2] - X[1]) * (Y[0] - Y[2])
        if abs(d) < 1e-9:
            continue
        l0 = ((Y[1] - Y[2]) * (gx - X[2]) + (X[2] - X[1]) * (gy - Y[2])) / d
        l1 = ((Y[2] - Y[0]) * (gx - X[2]) + (X[0] - X[2]) * (gy - Y[2])) / d
        l2 = 1 - l0 - l1
        ins = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not ins.any():
            continue
        dz = l0 * D[0] + l1 * D[1] + l2 * D[2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        ok = ins & (dz < sub)
        if not ok.any():
            continue
        sub[ok] = dz[ok]
        tx = l0[..., None] * UV[k, 0] + l1[..., None] * UV[k, 1] + l2[..., None] * UV[k, 2]
        col = tex[np.clip((tx[..., 1] * H).astype(int), 0, H - 1), np.clip((tx[..., 0] * W).astype(int), 0, W - 1)]
        if vcol is not None:
            if wprefix:
                col = l0[..., None] * vcol[t[0]] + l1[..., None] * vcol[t[1]] + l2[..., None] * vcol[t[2]]
            elif (vcol[t] >= 0).all():
                col = (1 - tint) * col + tint * (l0[..., None] * vcol[t[0]] + l1[..., None] * vcol[t[1]] + l2[..., None] * vcol[t[2]])
        im[y0:y1 + 1, x0:x1 + 1][ok] = col[ok]
    return im


for v in ["front", "right", "back", "left"]:
    I = Image.fromarray((np.clip(raster(v), 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(I)
    for zz in np.arange(0, TOP, 0.1):
        yy = (TOP - zz) * RES / 0.9
        d.line([(0, yy), (8, yy)], fill=(255, 255, 0))
        d.text((10, yy - 5), f"{zz:.1f}", fill=(255, 255, 0))
    I.save(f"{prefix}-{v}.png")
print("wrote", prefix + "-front|right|back|left.png")
