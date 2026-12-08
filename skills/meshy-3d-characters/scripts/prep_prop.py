"""Shrink a Meshy prop GLB for the game: texture down to --tex px (default 512), JPEG, centred on its bounding box.

Usage: python3 -I prep_prop.py -- IN.glb OUT.glb [--tex 512] [--ground]
--ground: centre on x/z only and put the lowest point on y = 0 (scenery props that stand on the terrain).
"""
import sys, bpy, mathutils
a = sys.argv[sys.argv.index("--") + 1:]
tex = int(a[a.index("--tex") + 1]) if "--tex" in a else 512
src, out = a[0], a[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
mn = mathutils.Vector((1e9,) * 3); mx = -mn
for o in meshes:
    for v in o.bound_box:
        p = o.matrix_world @ mathutils.Vector(v)
        mn = mathutils.Vector(map(min, mn, p)); mx = mathutils.Vector(map(max, mx, p))
c = (mn + mx) / 2
if "--ground" in a: c.z = mn.z  # Blender z is glTF y
for o in meshes:
    if o.parent is None: o.location -= c
for img in bpy.data.images:
    if img.size[0] > tex: img.scale(tex, tex)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_image_format="JPEG", export_jpeg_quality=85)
print("WROTE", out, "size", tuple(round(x, 3) for x in (mx - mn)))

# Godot 4.7 cannot read the JPEGs Blender writes: re-encode them (tools/art/fix_glb_jpeg.py).
import subprocess, os
subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fix_glb_jpeg.py"), out], check=True)
