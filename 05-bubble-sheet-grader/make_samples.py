"""Generate a synthetic class: filled answer sheets photographed with a phone, plus ground truth.

Students have an ability; questions have a difficulty (a simple IRT model), so the scores and the
item analysis behave like a real exam. Each answer is one of:
  firm mark (blue pen / black pen / pencil) . blank . two bubbles filled . a faint half-filled mark
  (should be flagged for REVIEW) . an erased answer plus a new firm one (should read the new one)
Each sheet is then "photographed": perspective, lighting gradient, shadow, blur, noise, JPEG.

Outputs: samples/sheet_XX.jpg, samples/key.csv, samples/ground_truth.json
Usage:   python make_samples.py --students 24
"""
import argparse
import json
import os

import cv2
import numpy as np


def load_template(d="template"):
    lay = json.load(open(os.path.join(d, "layout.json")))
    sheet = cv2.imread(os.path.join(d, "sheet.png"), cv2.IMREAD_GRAYSCALE)
    return lay, sheet


def blob(rng, shape, cx, cy, r, coverage):
    """Irregular filled mark (soft-edged) centred near (cx, cy)."""
    h, w = shape
    n = 24
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = r * coverage * (1 + 0.08 * rng.standard_normal(n))
    ox, oy = rng.normal(0, 0.12 * r, 2)
    pts = np.c_[cx + ox + rad * np.cos(ang), cy + oy + rad * np.sin(ang)]
    m = np.zeros(shape, np.float32)
    cv2.fillPoly(m, [np.int32(pts * 4)], 1.0, lineType=cv2.LINE_AA, shift=2)
    return cv2.GaussianBlur(m, (0, 0), 0.8)


def partial(rng, shape, cx, cy, r):
    """Faint / half-hearted mark: a few strokes covering ~30-45 % of the bubble."""
    m = np.zeros(shape, np.float32)
    for _ in range(rng.integers(2, 4)):
        a = rng.uniform(0, np.pi)
        dx, dy = 0.8 * r * np.cos(a), 0.8 * r * np.sin(a)
        off = rng.normal(0, 0.25 * r, 2)
        cv2.line(m, (int(cx - dx + off[0]), int(cy - dy + off[1])), (int(cx + dx + off[0]), int(cy + dy + off[1])),
                 1.0, int(rng.integers(3, 6)), cv2.LINE_AA)
    return m


def fill_sheet(rng, lay, sheet, ink, answers, sid):
    """Draw the student's marks on the sheet. Returns a BGR image."""
    img = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR).astype(np.float32)
    shape = sheet.shape
    ink = np.array(ink, np.float32)
    total = np.zeros(shape, np.float32)          # strength of ink at each pixel
    erased = np.zeros(shape, np.float32)
    by_q = {}
    for b in lay["bubbles"]:
        by_q.setdefault((b["kind"], b.get("q", b.get("col"))), {})[b.get("opt", b.get("val"))] = b
    pencil = ink[0] == ink[1] == ink[2]
    strength = 0.78 if pencil else 0.95
    for c, digit in enumerate(sid):
        b = by_q[("id", c)][int(digit)]
        total = np.maximum(total, strength * blob(rng, shape, b["x"], b["y"], b["r"], rng.uniform(0.85, 1.05)))
    for q, (kind, opts) in answers.items():
        row = by_q[("q", q)]
        for o in opts:
            b = row[o]
            if kind == "partial":
                total = np.maximum(total, 0.85 * strength * partial(rng, shape, b["x"], b["y"], b["r"]))
            elif kind == "erased" and o != opts[0]:      # opts = [new answer, erased old answer]
                erased = np.maximum(erased, rng.uniform(0.15, 0.3) * blob(rng, shape, b["x"], b["y"], b["r"], 0.95))
            else:
                total = np.maximum(total, strength * blob(rng, shape, b["x"], b["y"], b["r"], rng.uniform(0.8, 1.05)))
    if pencil:                                   # graphite grain
        total *= np.clip(1 + 0.15 * rng.standard_normal(shape), 0.6, 1.2).astype(np.float32)
    # scribble a "name"
    for k in range(6):
        x0 = 260 + k * 55
        pts = np.c_[x0 + np.arange(0, 50, 5), 190 + 10 * np.sin(np.arange(0, 50, 5) / rng.uniform(4, 8))]
        cv2.polylines(img, [np.int32(pts)], False, tuple(float(v) for v in ink), 2, cv2.LINE_AA)
    img = img * (1 - erased[..., None]) + 150 * erased[..., None]           # grey smudge left by eraser
    img = img * (1 - total[..., None]) + ink * total[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def photograph(rng, page, W=1800, H=2400):
    """Place the page on a desk with random perspective and lighting (as in project 01)."""
    h, w = page.shape[:2]
    scale = rng.uniform(0.72, 0.86) * min(W / w, H / h)
    cw, ch = w * scale, h * scale
    cx, cy = W / 2 + rng.uniform(-0.04, 0.04) * W, H / 2 + rng.uniform(-0.03, 0.03) * H
    base = np.float32([[cx - cw / 2, cy - ch / 2], [cx + cw / 2, cy - ch / 2],
                       [cx + cw / 2, cy + ch / 2], [cx - cw / 2, cy + ch / 2]])
    a = np.radians(rng.uniform(-12, 12))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = (base - [cx, cy]) @ R.T + [cx, cy] + rng.uniform(-0.05, 0.05, (4, 2)) * [cw, ch]
    m = 0.02 * np.array([W, H])
    span = dst.max(0) - dst.min(0)
    dst = (dst - dst.mean(0)) * min(1.0, *((np.array([W, H]) - 2 * m) / span)) + dst.mean(0)
    dst += np.maximum(0, m - dst.min(0)) - np.maximum(0, dst.max(0) - ([W, H] - m))
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst.astype(np.float32))
    desk = np.ones((H, W, 3), np.float32) * (np.array([70, 100, 140]) + rng.integers(-25, 25, 3))
    desk += cv2.GaussianBlur(rng.normal(0, 14, (H, W)), (0, 0), 4)[..., None]
    warped = cv2.warpPerspective(page, Hm, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
    mask = cv2.warpPerspective(np.full((h, w), 1.0, np.float32), Hm, (W, H))[..., None]
    photo = warped * mask + desk * (1 - mask)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = rng.uniform(-1, 1, 2)
    light = 1 + 0.22 * ((xx / W - 0.5) * g[0] + (yy / H - 0.5) * g[1])
    sx, sy, sr = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.2, 0.45) * max(W, H)
    light *= 1 - rng.uniform(0.1, 0.35) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sr ** 2))
    photo = cv2.GaussianBlur(photo * light[..., None], (0, 0), rng.uniform(0.6, 1.3))
    photo += rng.normal(0, rng.uniform(2, 5), photo.shape)
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 92))])[1], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=24)
    ap.add_argument("--out", default="samples")
    ap.add_argument("--seed", type=int, default=381)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    lay, sheet = load_template()
    opts, nq = lay["options"], lay["n_questions"]
    os.makedirs(args.out, exist_ok=True)
    key = [opts[i] for i in rng.integers(0, len(opts), nq)]
    difficulty = rng.normal(0, 1, nq)
    inks = {"blue pen": (140, 50, 25), "black pen": (30, 30, 30), "pencil": (75, 75, 75)}
    gt = {}
    for s in range(args.students):
        ability = rng.normal(0.4, 1.0)
        sid = "".join(str(d) for d in rng.integers(0, 10, lay["id_digits"]))
        ink_name = list(inks)[s % 3]
        answers, truth = {}, {}
        for q in range(1, nq + 1):
            correct = rng.random() < 1 / (1 + np.exp(-1.7 * (ability - difficulty[q - 1])))
            pick = key[q - 1] if correct else rng.choice([o for o in opts if o != key[q - 1]])
            u = rng.random()
            if u < 0.04:
                answers[q], truth[q] = ("firm", []), "BLANK"
            elif u < 0.08:
                other = rng.choice([o for o in opts if o != pick])
                answers[q], truth[q] = ("firm", [pick, other]), "MULTI"
            elif u < 0.11:
                answers[q], truth[q] = ("partial", [pick]), "REVIEW"
            elif u < 0.15:
                old = rng.choice([o for o in opts if o != pick])
                answers[q], truth[q] = ("erased", [pick, old]), pick
            else:
                answers[q], truth[q] = ("firm", [pick]), pick
        page = fill_sheet(rng, lay, sheet, inks[ink_name], answers, sid)
        name = f"sheet_{s:02d}.jpg"
        cv2.imwrite(os.path.join(args.out, name), photograph(rng, page), [cv2.IMWRITE_JPEG_QUALITY, 90])
        gt[name] = dict(student_id=sid, ink=ink_name, answers=truth)
    with open(os.path.join(args.out, "key.csv"), "w") as f:
        f.write("question,answer\n" + "".join(f"{q + 1},{a}\n" for q, a in enumerate(key)))
    json.dump(gt, open(os.path.join(args.out, "ground_truth.json"), "w"), indent=1)
    print(f"wrote {args.students} sheets + key.csv + ground_truth.json to {args.out}/")


if __name__ == "__main__":
    main()
