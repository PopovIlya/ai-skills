"""Builds a comparison sheet from frames named NAME-clip-view.png. Usage: python3 -I compare_sheet.py DIR OUT.png NAME[=label] ... -- clip-view ..."""
import sys
from PIL import Image, ImageDraw
d, out = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
cut = rest.index("--")
cols = [a.split("=") if "=" in a else (a, a) for a in rest[:cut]]
rows = rest[cut + 1:]
W, H = 480, 270
sheet = Image.new("RGB", (W * len(cols) + 110, H * len(rows) + 28), (20, 20, 24))
dr = ImageDraw.Draw(sheet)
for ci, (n, label) in enumerate(cols):
    dr.text((110 + ci * W + 8, 8), label, fill=(255, 255, 255))
for ri, row in enumerate(rows):
    dr.text((6, 28 + ri * H + H // 2), row, fill=(255, 255, 255))
    for ci, (n, _) in enumerate(cols):
        im = Image.open(f"{d}/{n}-{row}.png").convert("RGB").resize((W, H), Image.LANCZOS)
        sheet.paste(im, (110 + ci * W, 28 + ri * H))
sheet.save(out)
