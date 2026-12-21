"""Compare detectors against the simulator's ground truth.

Metrics (over every bay in every frame after the 50-frame start-up):
  accuracy, F1 for 'occupied', false changes (a detected state change with no true change in that
  bay within +/-3 s), missed changes, and the median delay to report a true change.

Usage:  python evaluate.py --data data/seed1 data/seed2 data/seed3
"""
import argparse
import os

import cv2
import numpy as np

from parking import Mog2OnlyDetector, OccupancyDetector, Params, load_bays

def _p(**kw):
    p = Params()
    for k, v in kw.items():
        setattr(p, k, v)
    return p


CONFIGS = {
    "MOG2 only (background subtraction)": lambda b, s: Mog2OnlyDetector(b, s),
    "Edge energy, per frame": lambda b, s: OccupancyDetector(b, s, use_motion=False, use_hysteresis=False),
    "Edge + hysteresis, 3-frame persistence (default)": lambda b, s: OccupancyDetector(b, s, use_motion=False),
    "Edge + hysteresis, 12-frame persistence": lambda b, s: OccupancyDetector(b, s, _p(persist=12), use_motion=False),
    "Default + MOG2 motion gate": lambda b, s: OccupancyDetector(b, s, use_motion=True),
}


def changes(seq):
    """List of (frame, bay, new_state) where the state flips."""
    d = np.argwhere(np.diff(seq.astype(int), axis=0) != 0)
    return [(t + 1, b, int(seq[t + 1, b])) for t, b in d]


def score(pred, gt, start=50, early=10, late=150):
    """Accuracy/F1 over bay-frames, plus a one-to-one matching of detected to true state changes
    (same bay, same direction, reported between 1 s before and 15 s after the true change)."""
    P, G = pred[start:], gt[start:]
    acc = (P == G).mean()
    tp = ((P == 1) & (G == 1)).sum()
    prec, rec = tp / max(1, (P == 1).sum()), tp / max(1, (G == 1).sum())
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    pc, gc = changes(P), changes(G)
    used, delays = set(), []
    for t, b, s in gc:
        cands = [(tt - t, j) for j, (tt, bb, ss) in enumerate(pc)
                 if j not in used and bb == b and ss == s and -early <= tt - t <= late]
        if cands:
            dt, j = min(cands)
            used.add(j)
            delays.append(dt)
    return dict(acc=acc, f1=f1, false=len(pc) - len(used), missed=len(gc) - len(used), n_changes=len(gc),
                delay=float(np.median(delays)) if delays else float("nan"))


def run(det_factory, data):
    bays, _ = load_bays(os.path.join(data, "bays.json"))
    cap = cv2.VideoCapture(os.path.join(data, "lot.mp4"))
    ok, f = cap.read()
    det = det_factory(bays, f.shape)
    out = []
    while ok:
        out.append(det.update(f)[0])
        ok, f = cap.read()
    return np.array(out, np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/seed1", "data/seed2", "data/seed3"])
    ap.add_argument("--out", default="results/evaluation.md")
    args = ap.parse_args()
    lines = ["# Parking occupancy evaluation", "",
             "Every bay in every frame after a 5 s start-up. Detected state changes are matched one-to-one to true",
             "changes (same bay, same direction, -1 s to +15 s); unmatched detections are false changes (flicker,",
             "false alarms). Delay = median time from a true change to its report.", "",
             "| Clip | Detector | Accuracy | F1 (occupied) | False changes | Missed changes | Median delay |",
             "|---|---|---|---|---|---|---|"]
    for data in args.data:
        gt = np.load(os.path.join(data, "ground_truth.npy"))
        for name, fac in CONFIGS.items():
            pred = run(fac, data)
            s = score(pred, gt[:len(pred)])
            lines.append(f"| {os.path.basename(data)} | {name} | {s['acc']:.2%} | {s['f1']:.3f} | {s['false']} | "
                         f"{s['missed']}/{s['n_changes']} | {s['delay'] / 10:.1f} s |")
            print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
