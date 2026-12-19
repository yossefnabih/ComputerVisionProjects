"""Build results/demo.gif: photo -> markers -> rectified + bubble contours -> graded sheet.

Usage:  python make_demo.py --image examples/sheet_03.jpg --key examples/key.csv
"""
import argparse
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import grader
from grade import annotate, load_key

W, H = 1000, 720


def panel(left, right, caption):
    canvas = np.full((H, W, 3), 235, np.uint8)
    for i, im in enumerate((left, right)):
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
        s = min((W // 2 - 20) / im.shape[1], (H - 60) / im.shape[0])
        r = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        x = 10 + i * (W // 2) + (W // 2 - 20 - r.shape[1]) // 2
        canvas[50:50 + r.shape[0], x:x + r.shape[1]] = r
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        f = ImageFont.load_default()
    d.text((14, 12), caption, fill=(20, 20, 20), font=f)
    return pil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="examples/sheet_03.jpg")
    ap.add_argument("--key", default="examples/key.csv")
    ap.add_argument("--out", default="results/demo.gif")
    args = ap.parse_args()
    layout = json.load(open("template/layout.json"))
    key = load_key(args.key)
    img = cv2.imread(args.image)
    res = grader.read_sheet(img, layout)
    marked = img.copy()
    for p in res["markers"]:
        cv2.circle(marked, tuple(np.int32(p)), 45, (0, 0, 255), 8, cv2.LINE_AA)
    cv2.polylines(marked, [np.int32(res["markers"])], True, (0, 0, 255), 4, cv2.LINE_AA)
    flat = cv2.cvtColor(res["flat"], cv2.COLOR_GRAY2BGR)
    for c in grader.detect_bubbles(res["flat"], layout["bubbles"][0]["r"]):
        cv2.circle(flat, tuple(np.int32(c)), 4, (255, 120, 0), -1)
    graded = annotate(img, res, layout, key)
    s = grader.score(res["answers"], key)
    rev = sum(a == "REVIEW" for a in res["answers"].values())
    frames = [panel(img, img, "1. Phone photo of a filled answer sheet"),
              panel(img, marked, "2. Four corner markers found (contours)"),
              panel(marked, flat, "3. Homography + shading removal; bubble contours (blue)"),
              panel(flat, graded, f"4. ID {res['student_id']}, score {s}/40, {rev} faint mark(s) flagged")]
    frames = [f.quantize(colors=160, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=[1600, 1800, 2000, 3500], loop=0)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
