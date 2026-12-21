"""Photos of handwritten Arabic words (letters written separately, as on boxed forms), built ONLY
from the AHCD test writers, so the reader never saw this handwriting.

Each word: real handwritten letter images (test set) placed right to left with random size,
spacing and baseline wobble -> dark ink on textured paper -> small rotation, uneven light, blur,
noise and JPEG compression. The true text is saved.

Usage:  python make_words.py --n 200 --out data/words
"""
import argparse
import json
import os

import cv2
import numpy as np

import chars

WORDS = ["مصر", "علم", "كتاب", "بحث", "طالب", "درس", "قلم", "شمس", "باب", "نور", "جبل", "بيت", "ورد", "سلام",
         "حلم", "فجر", "صيف", "ظل", "غيم", "صبر", "عمل", "خير", "زيت", "ذهب", "ثلج", "قمر", "نهر", "بحر",
         "سحاب", "شجر", "لون", "حرف", "رسم", "فكر", "جد", "عقل", "صوت", "ضيف", "طريق", "مكتب"]
MAP = {c: i for i, c in enumerate(chars.LETTERS)}
MAP["أ"] = 0                        # alef with hamza -> the alef class


def encode(word):
    return [MAP[c] for c in word if c in MAP]


def render(rng, word, X, y):
    letters = encode(word)
    pieces = []
    for k in letters:
        img = X[rng.choice(np.where(y == k)[0])]
        ys, xs = np.nonzero(img > 100)
        crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        s = rng.uniform(1.6, 2.3)
        pieces.append(cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                                 interpolation=cv2.INTER_CUBIC))
    gaps = [int(rng.integers(9, 18)) for _ in pieces]
    W = sum(p.shape[1] for p in pieces) + sum(gaps) + 60
    H = max(p.shape[0] for p in pieces) + 70
    ink = np.zeros((H, W), np.float32)
    x = W - 30                                                     # right to left
    for p, g in zip(pieces, gaps):
        x -= p.shape[1]
        y0 = (H - p.shape[0]) // 2 + int(rng.integers(-4, 5))
        ink[y0:y0 + p.shape[0], x:x + p.shape[1]] = np.maximum(ink[y0:y0 + p.shape[0], x:x + p.shape[1]], p / 255.0)
        x -= g
    # paper + ink colour
    paper = np.array([228, 236, 240], np.float32) * (1 + 0.04 * cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6))[..., None]
    col = np.array([[120, 40, 20], [35, 35, 35], [150, 60, 40]][rng.integers(3)], np.float32)
    ink = cv2.GaussianBlur(ink, (0, 0), 0.7)[..., None]
    img = paper * (1 - ink) + col * ink
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-4, 4), 1.0)
    img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = rng.uniform(-1, 1, 2)
    img *= (1 + 0.18 * ((xx / W - 0.5) * g[0] + (yy / H - 0.5) * g[1]))[..., None]
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.0)) + rng.normal(0, rng.uniform(2, 5), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 92))])[1], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/words")
    ap.add_argument("--seed", type=int, default=14)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    _, _, X, y = chars.load_ahcd()                                  # TEST writers only
    os.makedirs(args.out, exist_ok=True)
    gt = {}
    for i in range(args.n):
        w = WORDS[i % len(WORDS)]
        name = f"word_{i:03d}.jpg"
        cv2.imwrite(os.path.join(args.out, name), render(rng, w, X, y))
        gt[name] = "".join(chars.LETTERS[k] for k in encode(w))   # canonical letters (ا -> أ class)
    json.dump(gt, open(os.path.join(args.out, "ground_truth.json"), "w"), ensure_ascii=False, indent=0)
    print(f"wrote {args.n} word photos to {args.out}/")


if __name__ == "__main__":
    main()
