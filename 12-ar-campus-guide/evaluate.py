"""Pose and overlay accuracy against the renderer's exact camera poses.

Per frame: rotation error (deg), translation error (mm), and the OVERLAY error: how far (px) the
info panel and arrow corners land from where the true pose puts them. Jitter = RMS of the
frame-to-frame acceleration of the overlay corners minus that of the true motion (pure shake).

Usage:  python evaluate.py --data data/seq1 data/seq2
"""
import argparse
import json
import os

import cv2
import numpy as np

import ar

CONFIGS = {"single marker, IPPE_SQUARE, raw": dict(single=True, smooth=False, disambiguate=False),
           "2x2 board, raw": dict(smooth=False, disambiguate=False),
           "2x2 board + 1-marker jump check": dict(smooth=False),
           "+ One-Euro smoothing (default)": dict()}
PTS = np.vstack([ar.PANEL, np.vstack([f[0] for f in ar.arrow_mesh()])])


def rot_err(r1, r2):
    R = cv2.Rodrigues(np.asarray(r1, float))[0].T @ cv2.Rodrigues(np.asarray(r2, float))[0]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def run(data, cfg):
    meta = json.load(open(os.path.join(data, "poses.json")))
    K, dist = np.array(meta["K"]), np.array(meta["dist"])
    tr = ar.Tracker(K, dist, fps=meta["fps"], **cfg)
    cap = cv2.VideoCapture(os.path.join(data, "video.mp4"))
    rows = []
    for g in meta["frames"]:
        ok, img = cap.read()
        if not ok:
            break
        p = tr.update(img)
        gt_px = cv2.projectPoints(PTS, np.array(g["rvec"]), np.array(g["tvec"]), K, dist)[0].reshape(-1, 2)
        if p is None:
            rows.append(dict(ok=False, hand=g["hand"]))
            continue
        est_px = cv2.projectPoints(PTS, p["rvec"], p["tvec"], K, dist)[0].reshape(-1, 2)
        rows.append(dict(ok=True, held=p["held"], hand=g["hand"], n=p["n_markers"],
                         rot=rot_err(p["rvec"], g["rvec"]), trans=float(np.linalg.norm(np.array(p["tvec"]) - g["tvec"])),
                         px=float(np.linalg.norm(est_px - gt_px, axis=1).mean()), est_px=est_px, gt_px=gt_px))
    return rows


def jitter(rows):
    """RMS (px/frame^2) of overlay acceleration that the true motion does not have."""
    v = []
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        if a["ok"] and b["ok"] and c["ok"]:
            e = (c["est_px"] - 2 * b["est_px"] + a["est_px"]) - (c["gt_px"] - 2 * b["gt_px"] + a["gt_px"])
            v.append(np.sqrt((e ** 2).sum(1).mean()))
    return float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")


def summarize(rows):
    ok = [r for r in rows if r["ok"]]
    pick = lambda k, sub: np.array([r[k] for r in sub]) if sub else np.array([np.nan])
    hand = [r for r in ok if r["hand"]]
    return dict(cover=len(ok) / len(rows), n_hand=sum(r["hand"] for r in rows), held=sum(r.get("held", False) for r in ok),
                cover_hand=len(hand) / max(1, sum(r["hand"] for r in rows)),
                rot=np.median(pick("rot", ok)), trans=np.median(pick("trans", ok)),
                px=np.median(pick("px", ok)), px95=np.percentile(pick("px", ok), 95),
                px_hand=np.median(pick("px", hand)), flips=int(sum(r["rot"] > 10 for r in ok)), jit=jitter(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/seq1", "data/seq2"])
    ap.add_argument("--out", default="results/evaluation.md")
    args = ap.parse_args()
    lines = ["# AR campus guide evaluation", "",
             "Rendered hand-held videos (my phone's Lab 8 calibration, 720x960, 30 fps, +/-35 deg sweeps, 380-720 mm,",
             "hand tremor, motion blur, a hand covering part of the sign for 25 % of the frames). Errors against the",
             "renderer's exact camera pose. Overlay error = mean distance between where the 3-D panel/arrow corners are",
             "drawn and where they should be.", "",
             "| Video | Pose method | Frames with a pose (held) | ...while the hand covers the sign | Rotation error (median) | "
             "Translation error (median) | Overlay error (median / 95th pct) | Pose flips (> 10 deg) | Jitter |",
             "|---|---|---|---|---|---|---|---|---|"]
    for data in args.data:
        for name, cfg in CONFIGS.items():
            s = summarize(run(data, cfg))
            lines.append(f"| {os.path.basename(data)} | {name} | {s['cover']:.0%} ({s['held']}) | {s['cover_hand']:.0%} | {s['rot']:.2f} deg | "
                         f"{s['trans']:.1f} mm | {s['px']:.1f} / {s['px95']:.1f} px | {s['flips']} | {s['jit']:.2f} px |")
            print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
