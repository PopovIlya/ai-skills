#!/usr/bin/env python3
"""Sanity checks for a screenshot frame (design world-1, section 16).

Usage: check_frame.py frame.png [--max-black 0.10] [--max-dark 0.01] [--min-mean 25] [--min-contrast 18] [--hud-free]

Reports the share of near-black pixels (the old black "table" shows up here), the mean luminance and the contrast
(standard deviation), and exits 1 if a limit is broken. Needs Pillow and numpy.
"""
import argparse
import sys

import numpy as np
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("--max-black", type=float, default=0.10, help="largest share of pixels with luminance < 14 (the old black table was over 0.3)")
    ap.add_argument("--max-dark", type=float, default=None, help="largest share of pixels with luminance < 12/255 (no black void; use with --hide-hud frames)")
    ap.add_argument("--min-mean", type=float, default=25.0)
    ap.add_argument("--min-contrast", type=float, default=18.0)
    args = ap.parse_args()

    img = np.asarray(Image.open(args.frame).convert("RGB"), dtype=np.float32)
    luma = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    black = float((luma < 14).mean())
    dark = float((luma < 12).mean())
    mean = float(luma.mean())
    contrast = float(luma.std())
    h, w = luma.shape
    # vertical-edge energy of the central third: relief and cliffs raise it, a flat grey mass does not
    centre = luma[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
    edges = float(np.abs(np.diff(centre, axis=1)).mean() + np.abs(np.diff(centre, axis=0)).mean())
    print(f"{args.frame}: {w}x{h} mean {mean:.1f} contrast {contrast:.1f} black {black * 100:.2f}% dark {dark * 100:.2f}% edge-energy {edges:.2f}")

    failed = []
    if black > args.max_black:
        failed.append(f"black share {black:.3f} > {args.max_black}")
    if args.max_dark is not None and dark > args.max_dark:
        failed.append(f"dark share {dark:.4f} > {args.max_dark}")
    if mean < args.min_mean:
        failed.append(f"mean {mean:.1f} < {args.min_mean}")
    if contrast < args.min_contrast:
        failed.append(f"contrast {contrast:.1f} < {args.min_contrast}")
    for f in failed:
        print("FAIL:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
