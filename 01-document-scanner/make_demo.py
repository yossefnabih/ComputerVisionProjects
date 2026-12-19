"""Build results/demo.gif: photo -> detected corners -> flattened -> clean scan.

Usage:  python make_demo.py --images examples/real_id.jpg examples/page_00.jpg
"""
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import scanner

W, H = 900, 520


def fit(img, w, h):
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 245, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return canvas


def frame(left, right, caption):
    pane = np.full((H, W, 3), 245, np.uint8)
    pane[40:H, 10:W // 2 - 5] = fit(left, W // 2 - 15, H - 40)
    pane[40:H, W // 2 + 5:W - 10] = fit(right, W // 2 - 15, H - 40)
    im = Image.fromarray(cv2.cvtColor(pane, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        f = ImageFont.load_default()
    d.text((14, 8), caption, fill=(20, 20, 20), font=f)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", default=["examples/real_id.jpg", "examples/page_00.jpg"])
    ap.add_argument("--out", default="results/demo.gif")
    args = ap.parse_args()
    frames, durations = [], []
    for path in args.images:
        img = cv2.imread(path)
        paper = "id" if "id" in path.split("/")[-1] else "a4"
        q, method = scanner.find_document(img)
        vis = img.copy()
        cv2.polylines(vis, [np.int32(q)], True, (0, 200, 0), 6, cv2.LINE_AA)
        for p in q:
            cv2.circle(vis, tuple(np.int32(p)), 14, (0, 0, 255), -1)
        warped = scanner.warp_document(img, q, paper)
        mode = "color" if paper == "id" else "bw"
        steps = [(img, img, "1. Phone photo"),
                 (img, vis, f"2. Page corners found ({method})"),
                 (vis, warped, "3. Homography -> flat page"),
                 (img, scanner.enhance(warped, mode), "4. Shading removed + clean scan")]
        for a, b, cap in steps:
            frames.append(frame(a, b, cap))
            durations.append(1400)
        durations[-1] = 2600
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
