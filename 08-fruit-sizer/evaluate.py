"""Accuracy of the fruit sizer on ray-traced photos with exact ground truth.

For every fruit: detected? length and width error (mm) for
  * this pipeline (silhouette tangency fit of a spheroid resting on the table)
  * Lab 8's flat method (outline back-projected onto the table)
plus two calibration ablations: no lens-distortion correction, and a focal length 5 % off.

Usage:  python evaluate.py --data data/renders      (writes results/evaluation.md)
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np

import sizer


def match(pred, gt_fruits, max_mm=20):
    pairs = []
    used = set()
    for g in gt_fruits:
        best = None
        for j, f in enumerate(pred):
            dd = np.hypot(f["x"] - g["center_mm"][0], f["y"] - g["center_mm"][1])
            if j not in used and dd < max_mm and (best is None or dd < best[0]):
                best = (dd, j)
        if best:
            used.add(best[1])
            pairs.append((g, pred[best[1]]))
        else:
            pairs.append((g, None))
    return pairs


def run(data, K, dist, mat, size):
    gt = json.load(open(os.path.join(data, "ground_truth.json")))
    rows = []
    for name, g in gt.items():
        img = cv2.imread(os.path.join(data, name))
        pose, fr = sizer.measure(img, K, dist, mat, size)
        measured = [f for f in fr if f["model"] != "partly hidden" and f["reliable"]] if pose else []
        hidden = [f for f in fr if f["model"] == "partly hidden" or not f.get("reliable", True)] if pose else []
        for t, f in match(measured, g["fruits"]):
            # a fruit that was not measured counts as 'flagged' when one of the hidden blobs covers it
            flagged = False
            if f is None and hidden:
                c, _ = cv2.projectPoints(np.float64([[*t["center_mm"], t["width_mm"] / 2]]), pose["rvec"], pose["tvec"], K, dist)
                cx, cy = c.ravel().astype(int)
                flagged = any(0 <= cy < h.shape[0] and 0 <= cx < h.shape[1] and cv2.dilate(h, np.ones((41, 41), np.uint8))[cy, cx]
                              for h in (hf["mask"] for hf in hidden))
            rows.append(dict(img=name, type=t["type"], tilt=g["camera_tilt_deg"], L=t["length_mm"], Wd=t["width_mm"],
                             found=f is not None, flagged=flagged,
                             eL=(f["length_mm"] - t["length_mm"]) if f else np.nan,
                             eW=(f["width_mm"] - t["width_mm"]) if f else np.nan,
                             fL=(f["flat_length_mm"] - t["length_mm"]) if f else np.nan,
                             fW=(f["flat_width_mm"] - t["width_mm"]) if f else np.nan,
                             model=f["model"] if f else ""))
    return rows


def summary(rows, key_l="eL", key_w="eW"):
    e = np.abs(np.array([[r[key_l], r[key_w]] for r in rows if r["found"]]))
    rel = np.abs(np.array([[r[key_l] / r["L"], r[key_w] / r["Wd"]] for r in rows if r["found"]]))
    return dict(mae=e.mean(), p95=np.percentile(e, 95), rel=100 * rel.mean(), n=len(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/renders")
    ap.add_argument("--out", default="results/evaluation.md")
    args = ap.parse_args()
    K, dist, size = sizer.load_calibration()
    mat = sizer.load_mat()
    rows = run(args.data, K, dist, mat, size)
    n_f, n_found = len(rows), sum(r["found"] for r in rows)
    n_flag = sum(r["flagged"] for r in rows)
    colour = [r for r in rows if r["type"] != "egg"]
    full = summary(colour)
    flat = summary(colour, "fL", "fW")
    eggs = [r for r in rows if r["type"] == "egg"]
    egg_s = summary(eggs) if any(r["found"] for r in eggs) else None
    flat_signed = np.nanmean([r["fL"] for r in colour] + [r["fW"] for r in colour])
    lines = ["# Fruit sizer evaluation", "",
             f"{len(set(r['img'] for r in rows))} ray-traced photos, {n_f} fruit, camera tilt 10-45 deg, distance 380-520 mm,",
             "the phone's calibrated K + lens distortion. Errors over length AND width of every detected fruit.", "",
             f"- Fruit measured: **{n_found}/{n_f}** · flagged (partly hidden, or the fit does not explain the outline): "
             f"**{n_flag}** · missed: **{n_f - n_found - n_flag}**", "",
             "Headline errors are for coloured produce (apple, lemon, lime, orange, tomato); eggs are reported",
             "separately because pale-on-white segmentation is the known weak spot.", "",
             "| Method (coloured produce) | Mean abs error | 95th pct | Mean relative error |", "|---|---|---|---|",
             f"| **Spheroid tangency fit (this project)** | **{full['mae']:.2f} mm** | {full['p95']:.2f} mm | **{full['rel']:.2f} %** |",
             f"| Flat footprint method (outline back-projected onto the table) | {flat['mae']:.1f} mm | {flat['p95']:.1f} mm | "
             f"{flat['rel']:.1f} % (always too large: mean {flat_signed:+.1f} mm) |"]
    if egg_s:
        lines += ["", f"Eggs (pale on white paper): {sum(r['found'] for r in eggs)}/{len(eggs)} measured, "
                      f"{sum(r['flagged'] for r in eggs)} flagged, mean abs error {egg_s['mae']:.1f} mm ({egg_s['rel']:.1f} %): "
                      "the lit side of the egg is as white as the paper, so the silhouette is cut short."]
    # per type
    lines += ["", "| Fruit | n | Mean abs error (length / width) |", "|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        if r["found"]:
            by[r["type"]].append(r)
    for t, rs in sorted(by.items()):
        lines.append(f"| {t} | {len(rs)} | {np.mean([abs(r['eL']) for r in rs]):.2f} / {np.mean([abs(r['eW']) for r in rs]):.2f} mm |")
    # per tilt
    lines += ["", "| Camera tilt from vertical | Mean abs error |", "|---|---|"]
    for lo, hi in ((10, 20), (20, 30), (30, 45)):
        rs = [r for r in colour if r["found"] and lo <= r["tilt"] < hi]
        if rs:
            lines.append(f"| {lo}-{hi} deg | {summary(rs)['mae']:.2f} mm (n={len(rs)}) |")
    # calibration ablations
    lines += ["", "## How sensitive is it to the calibration? (same photos, coloured produce)", "", "| Calibration used | Mean abs error | Mean relative error |",
              "|---|---|---|", f"| Calibrated K + distortion | {full['mae']:.2f} mm | {full['rel']:.2f} % |"]
    K5 = K.copy()
    K5[0, 0] *= 1.05
    K5[1, 1] *= 1.05
    for label, K2, d2 in (("Lab 8 K, distortion ignored", K, np.zeros(5)),
                          ("focal length 5 % too long (no calibration), distortion ignored", K5, np.zeros(5))):
        s = summary([r for r in run(args.data, K2, d2, mat, size) if r["type"] != "egg"])
        lines.append(f"| {label} | {s['mae']:.2f} mm | {s['rel']:.2f} % |")
        print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
