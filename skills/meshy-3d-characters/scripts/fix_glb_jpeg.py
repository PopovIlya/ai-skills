# Re-encodes the JPEG textures embedded in .glb files (strips the ICC profile and Blender comments).
# Godot 4.7 fails to decode the Blender-exported JPEGs ("_jpeg_turbo_mem_loader_func" error) and the model loses its texture.
# Usage: python3 -I tools/art/fix_glb_jpeg.py godot/assets/models/*.glb   (then re-import in Godot). Needs Pillow.
import io, json, struct, sys
from PIL import Image
def fix(path):
    data = open(path, "rb").read()
    jlen = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + jlen])
    boff = 20 + jlen
    blen = struct.unpack("<I", data[boff:boff + 4])[0]
    blob = data[boff + 8:boff + 8 + blen]
    views = doc["bufferViews"]
    parts = {i: blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for i, v in enumerate(views)}
    changed = False
    for img in doc.get("images", []):
        if img.get("mimeType") != "image/jpeg" or "bufferView" not in img: continue
        im = Image.open(io.BytesIO(parts[img["bufferView"]])).convert("RGB")
        out = io.BytesIO(); im.save(out, "JPEG", quality=92)
        parts[img["bufferView"]] = out.getvalue(); changed = True
    if not changed: return
    new = bytearray()
    for i, v in enumerate(views):
        while len(new) % 4: new.append(0)
        v["byteOffset"] = len(new); v["byteLength"] = len(parts[i]); new += parts[i]
    while len(new) % 4: new.append(0)
    doc["buffers"][0]["byteLength"] = len(new)
    js = json.dumps(doc, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(new)
    open(path, "wb").write(b"glTF" + struct.pack("<II", 2, total) + struct.pack("<I", len(js)) + b"JSON" + js + struct.pack("<I", len(new)) + b"BIN\x00" + bytes(new))
    print("fixed", path)
for p in sys.argv[1:]: fix(p)
