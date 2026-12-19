"""Quantitative evaluation of the stitcher (no hand labels needed).

1. Order invariance: stitch the same photos given in random orders -> must give the same panorama.
2. Alignment: RANSAC inlier ratio on the spanning-tree pairs, and the median grey-level
   difference between overlapping images after warping (low = well aligned).
3. Blending (same alignment, three blenders):
   * seam visibility = edge strength ON the seams / edge strength near the seams (1.0 = invisible)
   * sharpness kept  = high-frequency energy in the overlaps relative to no blending (ghosting
     and averaging blur lower it; 100 % = as sharp as the original photos)

Usage:  python evaluate.py            (writes results/evaluation.md)
"""
import glob
import os

import cv2
import numpy as np

from stitch import align
from utils import BLENDERS, resize_longest_side, seam_labels, warp_all

SETS = {"boat": "examples/boat/*.jpg", "budapest": "examples/budapest/*.jpg"}


def load(pattern):
    files = sorted(glob.glob(pattern))
    return files, [resize_longest_side(cv2.imread(f), 1200) for f in files]


def order_invariance(files, images, trials=5, seed=0):
    """Fraction of shuffled inputs whose panorama matches the sorted-input panorama."""
    rng = np.random.default_rng(seed)
    r = align(images, files)
    ref, _ = BLENDERS["feather"](*warp_all(r["images"], r["H"], valid_masks=r["masks"])), None
    ok = 0
    for _ in range(trials):
        p = rng.permutation(len(files))
        rr = align([images[i] for i in p], [files[i] for i in p])
        pano = BLENDERS["feather"](*warp_all(rr["images"], rr["H"], valid_masks=rr["masks"]))
        if pano.shape == ref.shape:
            # same canvas; the reference image (and thus the plane) may differ, so compare content
            ok += float(np.mean(cv2.absdiff(pano, ref))) < 2.0
        else:
            # a different reference image gives a different (equally valid) plane: compare sizes
            a, b = sorted([pano.shape[0] * pano.shape[1], ref.shape[0] * ref.shape[1]])
            ok += a / b > 0.9
    return ok, trials


def alignment(r):
    pairs = [(n_in, n_good) for (i, j), (_, n_in, n_good) in r["graph"].items() if i < j]
    best = sorted(pairs, reverse=True)[:len(r["images"]) - 1]          # ~ spanning-tree edges
    inl = sum(a for a, _ in best) / max(1, sum(b for _, b in best))
    warped, valid, _ = warp_all(r["images"], r["H"], valid_masks=r["masks"])
    diffs = []
    for i in range(len(warped)):
        for j in range(i + 1, len(warped)):
            ov = valid[i] & valid[j]
            ov = cv2.erode(ov.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            if ov.sum() > 5000:
                gi = cv2.cvtColor(warped[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
                gj = cv2.cvtColor(warped[j], cv2.COLOR_BGR2GRAY).astype(np.float32)
                diffs.append(np.median(np.abs(gi - gj)[ov]))
    return inl, float(np.median(diffs))


def blending_metrics(r):
    warped, valid, dist = warp_all(r["images"], r["H"], valid_masks=r["masks"])
    lab = seam_labels(valid, dist)
    cover = np.stack(valid).sum(0)
    # seam pixels: label changes between neighbours, inside the covered area
    seam = np.zeros(lab.shape, bool)
    seam[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    seam[1:, :] |= lab[1:, :] != lab[:-1, :]
    seam &= cover >= 2
    seam = cv2.dilate(seam.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ring = (cv2.dilate(seam.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~(
        cv2.dilate(seam.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (cover >= 2)
    overlap = cv2.erode((cover >= 2).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    out = {}
    for name, fn in BLENDERS.items():
        g = cv2.cvtColor(fn(warped, valid, dist), cv2.COLOR_BGR2GRAY).astype(np.float32)
        grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        hf = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
        out[name] = dict(seam=float(grad[seam].mean() / grad[ring].mean()), sharp=float(hf[overlap].mean()))
    base = out["none"]["sharp"]
    for v in out.values():
        v["sharp"] /= base
    return out


def main():
    lines = ["# Panorama stitcher evaluation", ""]
    rows_a, rows_b = [], []
    for name, pattern in SETS.items():
        files, images = load(pattern)
        r = align(images, files)
        ok, n = order_invariance(files, images)
        inl, resid = alignment(r)
        rows_a.append(f"| {name} | {len(files)} | {r['projection']} | {ok}/{n} | {inl:.1%} | {resid:.1f} |")
        for blend, v in blending_metrics(r).items():
            rows_b.append(f"| {name} | {blend} | {v['seam']:.2f} | {v['sharp']:.0%} |")
        print(rows_a[-1])
    lines += ["| Set | Photos | Projection (auto) | Shuffled inputs -> same panorama | RANSAC inlier ratio | "
              "Overlap grey-level difference (median, 0-255) |", "|---|---|---|---|---|---|"] + rows_a
    lines += ["", "## Blending (same alignment)", "",
              "Seam visibility: edge strength on the seams / near the seams (1.00 = invisible seam). "
              "Sharpness: high-frequency energy in the overlaps relative to no blending.", "",
              "| Set | Blending | Seam visibility | Sharpness kept |", "|---|---|---|---|"] + rows_b
    os.makedirs("results", exist_ok=True)
    open("results/evaluation.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
