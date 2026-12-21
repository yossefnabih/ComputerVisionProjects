"""Run the occupancy detector on a video and write an annotated video + a per-second CSV.

Usage
    python run.py --video data/seed2/lot.mp4 --bays data/seed2/bays.json --out results/run
    python run.py --video 0 --bays my_bays.json           (0 = webcam / IP camera index)
"""
import argparse
import csv
import os

import cv2
import numpy as np

from parking import OccupancyDetector, draw, load_bays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--bays", required=True, help="JSON from draw_bays.py")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--motion-gate", action="store_true", help="only allow a bay to change after motion in it")
    args = ap.parse_args()
    bays, _ = load_bays(args.bays)
    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    ok, f = cap.read()
    if not ok:
        raise SystemExit(f"cannot read {args.video}")
    os.makedirs(args.out, exist_ok=True)
    det = OccupancyDetector(bays, f.shape, use_motion=args.motion_gate)
    vw = cv2.VideoWriter(os.path.join(args.out, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, f.shape[1::-1])
    rows, t = [], 0
    while ok:
        state, _, _ = det.update(f)
        vw.write(draw(f, bays, state, t, fps))
        if t % int(round(fps)) == 0:
            rows.append(dict(time_s=round(t / fps, 1), free=int((~state).sum()), **{f"bay_{i + 1}": int(s) for i, s in enumerate(state)}))
        ok, f = cap.read()
        t += 1
    vw.release()
    with open(os.path.join(args.out, "occupancy.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{t} frames -> {args.out}/annotated.mp4 and occupancy.csv (1 row per second); "
          f"auto threshold T = {det.T:.3f}")


if __name__ == "__main__":
    main()
