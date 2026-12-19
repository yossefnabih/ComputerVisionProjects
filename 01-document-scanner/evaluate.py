"""Score the scanner on the synthetic samples (ground-truth corners + text).

Metrics
  * corner error: max distance (px, 1600x1200 photo) between detected and true corners
  * success: every corner within 1 % of the image diagonal (20 px)
  * OCR character accuracy (needs Tesseract): raw photo vs scanned output

Usage:  python evaluate.py --samples samples [--ocr]
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

import scanner


def char_accuracy(pred, truth):
    """1 - (edit distance / length of truth), on lower-cased text with spaces collapsed."""
    norm = lambda s: " ".join(s.lower().split())
    a, b = norm(pred), norm(truth)
    try:
        from rapidfuzz.distance import Levenshtein
        d = Levenshtein.distance(a, b)
    except ImportError:
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        d = prev[-1]
    return max(0.0, 1 - d / max(1, len(b)))


def ocr(img):
    import pytesseract
    return pytesseract.image_to_string(img, config="--psm 3")


def corner_error(q, gt):
    return float(np.linalg.norm(q - gt, axis=1).max())


def run_strategy_only(img, fn):
    """Ablation: run a single strategy (no fallbacks)."""
    h, w = img.shape[:2]
    s = scanner.WORK / max(h, w)
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    area = small.shape[0] * small.shape[1]
    cands = [q for q in (fn(e, area) for e in scanner.edge_maps(small).values()) if q is not None]
    if not cands:
        return None
    return scanner.order_corners(max(cands, key=cv2.contourArea)) / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples")
    ap.add_argument("--ocr", action="store_true", help="also measure OCR accuracy (needs Tesseract)")
    ap.add_argument("--out", default="results/evaluation.md")
    args = ap.parse_args()

    gt_path = os.path.join(args.samples, "ground_truth.json")
    if not os.path.exists(gt_path):              # samples are not committed: regenerate them
        import subprocess, sys
        subprocess.run([sys.executable, "make_samples.py", "--out", args.samples], check=True)
    gt = json.load(open(gt_path))
    rows, methods, by_bg = [], Counter(), defaultdict(list)
    abl = defaultdict(list)
    for name, g in gt.items():
        img = cv2.imread(os.path.join(args.samples, name))
        true = np.float32(g["corners"])
        diag = np.hypot(*img.shape[:2])
        q, method = scanner.find_document(img)
        err = corner_error(q, true) if q is not None else float("inf")
        ok = err < 0.01 * diag
        methods[method] += 1
        by_bg[g["background"]].append(ok)
        for label, fn in (("contours only", scanner.by_contours), ("hough only", scanner.by_hough)):
            qa = run_strategy_only(img, fn)
            abl[label].append(qa is not None and corner_error(qa, true) < 0.01 * diag)
        row = {"name": name, "bg": g["background"], "method": method, "err": err, "ok": ok}
        if args.ocr:
            paper = "id" if name.startswith("id") else "a4"
            scanned, _, _ = scanner.scan(img, "gray", paper)
            row["ocr_raw"] = char_accuracy(ocr(img), g["text"])
            row["ocr_scan"] = char_accuracy(ocr(scanned), g["text"])
        rows.append(row)
        print(f"{name:12s} {g['background']:6s} {method:9s} err={err:7.2f}px {'OK' if ok else 'FAIL'}"
              + (f"  OCR raw {row['ocr_raw']:.1%} -> scan {row['ocr_scan']:.1%}" if args.ocr else ""))

    errs = np.array([r["err"] for r in rows if np.isfinite(r["err"])])
    n, n_ok = len(rows), sum(r["ok"] for r in rows)
    lines = ["# Evaluation on synthetic samples", "",
             f"- Samples: **{n}** ({sum(k.startswith('page') for k in gt)} A4 pages, "
             f"{sum(k.startswith('id') for k in gt)} ID cards), 1600x1200 px photos",
             f"- Detection success (all 4 corners within 1 % of the diagonal = 20 px): **{n_ok}/{n} ({n_ok / n:.0%})**",
             f"- Corner error: median **{np.median(errs):.2f} px**, mean {errs.mean():.2f} px, max {errs.max():.2f} px",
             f"- Strategy used: " + ", ".join(f"{k} {v}" for k, v in methods.most_common()), "",
             "| Background | Success |", "|---|---|"]
    lines += [f"| {bg} | {sum(v)}/{len(v)} |" for bg, v in sorted(by_bg.items())]
    lines += ["", "**Ablation (single strategy, no fallback)**", "", "| Strategy | Success |", "|---|---|"]
    lines += [f"| {k} | {sum(v)}/{len(v)} ({sum(v) / len(v):.0%}) |" for k, v in abl.items()]
    lines += [f"| full pipeline | {n_ok}/{n} ({n_ok / n:.0%}) |"]
    if args.ocr:
        raw = np.mean([r["ocr_raw"] for r in rows])
        scn = np.mean([r["ocr_scan"] for r in rows])
        lines += ["", f"**OCR character accuracy (Tesseract):** raw photo **{raw:.1%}** -> scanned **{scn:.1%}**"]
    report = "\n".join(lines)
    print("\n" + report)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(report + "\n")


if __name__ == "__main__":
    main()
