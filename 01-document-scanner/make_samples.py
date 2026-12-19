"""Generate realistic synthetic 'phone photos' of documents with known corners.

Each sample is a rendered A4 page or ID card, placed on a textured desk with a
random perspective, uneven lighting, a soft shadow, sensor noise, blur and JPEG
compression. The true corner positions are saved to samples/ground_truth.json,
so the detector can be scored exactly (see evaluate.py).

Usage:  python make_samples.py --n 30 --out samples
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts"]

PARAGRAPHS = [
    "Computer vision lets a machine turn pixels into decisions. A document scanner is a small "
    "but complete example: it finds the page, removes the perspective of the camera and cleans "
    "the lighting so that the text becomes easy to read and to search.",
    "The page boundary is found from strong edges. Four corners define a homography that maps "
    "the tilted page onto a flat rectangle. Adaptive thresholding then separates dark ink from "
    "bright paper even when one side of the page is in shadow.",
    "Students can use the tool to digitize lecture notes, forms and textbook pages. Batch mode "
    "processes a whole folder and writes one PDF, which keeps related pages together.",
    "Every stage can fail in a different way. Low contrast between paper and desk hides the "
    "edges, glare creates false edges, and a hand holding the page breaks the outline. A robust "
    "scanner tries several strategies and checks that the result is a plausible quadrilateral.",
]


def font(size, bold=False):
    names = ["DejaVuSerif-Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSerif.ttf", "arial.ttf"]
    for d in FONT_DIRS:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        test = (line + " " + word).strip()
        if draw.textlength(test, font=fnt) <= width:
            line = test
        else:
            lines.append(line)
            line = word
    return lines + [line]


def render_page(rng, w=1240, h=1754):
    """A4 page at 150 dpi: title, paragraphs, a small table. Returns (BGR image, text)."""
    img = Image.new("RGB", (w, h), tuple(int(v) for v in rng.integers(238, 256, 3)))
    d = ImageDraw.Draw(img)
    m = 110
    y = m
    title = "CSE381 Computer Vision - Lecture Notes " + str(rng.integers(1, 14))
    d.text((m, y), title, fill=(15, 15, 15), font=font(46, True))
    y += 95
    text = [title]
    body = font(30)
    for p in rng.permutation(PARAGRAPHS):
        for ln in wrap(d, p, body, w - 2 * m):
            d.text((m, y), ln, fill=(25, 25, 25), font=body)
            text.append(ln)
            y += 44
        y += 30
        if y > h - 520:
            break
    # small table
    rows = [("Stage", "Method"), ("Edges", "Canny"), ("Corners", "Contours / Hough"),
            ("Flatten", "Homography"), ("Clean", "Adaptive threshold")]
    for i, (a, b) in enumerate(rows):
        yy = y + 20 + i * 56
        d.rectangle([m, yy, w - m, yy + 56], outline=(30, 30, 30), width=2)
        d.line([m + 380, yy, m + 380, yy + 56], fill=(30, 30, 30), width=2)
        f = font(28, bold=(i == 0))
        d.text((m + 15, yy + 12), a, fill=(20, 20, 20), font=f)
        d.text((m + 395, yy + 12), b, fill=(20, 20, 20), font=f)
        text += [a, b]
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), "\n".join(text)


def render_id(rng, w=1012, h=638):
    """ID-card sized (85.6 x 54 mm) card with a coloured header and fields."""
    col = tuple(int(v) for v in rng.integers(40, 160, 3))
    img = Image.new("RGB", (w, h), (246, 244, 236))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 130], fill=col)
    d.text((40, 38), "MSA UNIVERSITY - STUDENT ID", fill=(255, 255, 255), font=font(44, True))
    d.rectangle([40, 170, 300, 520], fill=(190, 190, 195), outline=(90, 90, 90), width=3)
    d.ellipse([110, 210, 230, 330], fill=(140, 140, 150))
    d.rectangle([85, 345, 255, 500], fill=(140, 140, 150))
    sid = str(rng.integers(200000, 260000))
    fields = [("Name", "Sample Student"), ("ID", sid), ("Faculty", "Engineering"),
              ("Major", "Computer Systems"), ("Valid", "2026 - 2027")]
    text = ["MSA UNIVERSITY - STUDENT ID"]
    for i, (k, v) in enumerate(fields):
        d.text((340, 180 + i * 68), f"{k}: {v}", fill=(20, 20, 20), font=font(36))
        text.append(f"{k}: {v}")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), "\n".join(text)


def desk(rng, w, h):
    """Textured background: wood-like stripes, plain cloth, or a light (hard, low-contrast) desk."""
    kind = rng.choice(["wood", "dark", "light"], p=[0.45, 0.3, 0.25])
    if kind == "wood":
        base = np.array([60, 95, 140]) + rng.integers(-20, 20, 3)
        y = np.arange(h)[:, None] + 25 * np.sin(np.arange(w)[None, :] / rng.uniform(60, 140))
        stripes = (np.sin(y / rng.uniform(6, 14)) * 18)[..., None]
        bg = base[None, None, :] + stripes
    elif kind == "dark":
        bg = np.ones((h, w, 3)) * (np.array([45, 45, 50]) + rng.integers(-15, 25, 3))
    else:  # light desk: page and desk have similar brightness
        bg = np.ones((h, w, 3)) * (np.array([175, 180, 185]) + rng.integers(-15, 15, 3))
    bg += cv2.GaussianBlur(rng.normal(0, 12, (h, w, 1)), (0, 0), 3)[..., None] if bg.ndim == 3 else 0
    return np.clip(bg, 0, 255).astype(np.uint8), str(kind)


def place(rng, doc, W=1600, H=1200):
    """Warp the flat document into a W x H photo with random perspective; returns photo + corners."""
    h, w = doc.shape[:2]
    portrait = h > w
    if portrait:
        W, H = H, W
    scale = rng.uniform(0.55, 0.8) * min(W / w, H / h)
    cw, ch = w * scale, h * scale
    cx, cy = W / 2 + rng.uniform(-0.08, 0.08) * W, H / 2 + rng.uniform(-0.08, 0.08) * H
    base = np.float32([[cx - cw / 2, cy - ch / 2], [cx + cw / 2, cy - ch / 2],
                       [cx + cw / 2, cy + ch / 2], [cx - cw / 2, cy + ch / 2]])
    # rotation + independent corner jitter = perspective
    a = np.radians(rng.uniform(-20, 20))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = (base - [cx, cy]) @ R.T + [cx, cy]
    dst += rng.uniform(-0.09, 0.09, (4, 2)) * [cw, ch]
    # keep the whole page inside the frame with a margin (shift it back in if needed)
    m = 0.03 * np.array([W, H])
    span = dst.max(0) - dst.min(0)
    fit = min(1.0, *((np.array([W, H]) - 2 * m) / span))
    dst = (dst - dst.mean(0)) * fit + dst.mean(0)          # shrink if it cannot fit
    lo, hi = dst.min(0), dst.max(0)
    dst += np.maximum(0, m - lo) - np.maximum(0, hi - ([W, H] - m))
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    bg, kind = desk(rng, W, H)
    warped = cv2.warpPerspective(doc, Hm, (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Hm, (W, H))
    mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    photo = warped * mask + bg * (1 - mask)

    # lighting: a linear gradient + a soft shadow blob
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = rng.uniform(-1, 1, 2)
    light = 1 + 0.25 * ((xx / W - 0.5) * g[0] + (yy / H - 0.5) * g[1])
    sx, sy, sr = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.2, 0.5) * max(W, H)
    light *= 1 - rng.uniform(0.1, 0.35) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sr ** 2))
    photo = photo * light[..., None]
    photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.6, 1.4))
    photo += rng.normal(0, rng.uniform(2, 6), photo.shape)
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    q = int(rng.integers(70, 92))
    photo = cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return photo, dst, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="samples")
    ap.add_argument("--seed", type=int, default=381)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    gt = {}
    for i in range(args.n):
        is_id = i % 4 == 3
        doc, text = render_id(rng) if is_id else render_page(rng)
        photo, corners, kind = place(rng, doc)
        name = f"{'id' if is_id else 'page'}_{i:02d}.jpg"
        cv2.imwrite(os.path.join(args.out, name), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        gt[name] = {"corners": np.round(corners, 2).tolist(), "background": kind,
                    "size": [doc.shape[1], doc.shape[0]], "text": text}
    with open(os.path.join(args.out, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=1)
    print(f"wrote {args.n} samples to {args.out}/")


if __name__ == "__main__":
    main()
