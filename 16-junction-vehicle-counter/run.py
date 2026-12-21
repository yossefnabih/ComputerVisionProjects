"""Count and classify vehicles in a junction video.

Usage:
  python run.py --video data/seed2/junction.mp4 --calibration data/seed2/calibration.json \
                --roi data/seed2/roi.png --out results/annotated.mp4
Writes the annotated video (optional) and a CSV of every counted vehicle (time, exit, class, speed),
then prints the per-exit, per-class tallies.

For your own camera you need:
  calibration.json  "image_points": 4 road-marking corners in pixels, "ground_points_m": the same corners
                    in metres (tape-measured, any origin), "count_lines_m": {name: [[x1, y1], [x2, y2]]}
                    across the exit lanes, in the same metric frame
  roi.png           white = carriageway, black = everything else, same size as the video
"""
import argparse
import csv
import os
from collections import Counter as Tally

import cv2

import classifier as clf
from counter import Calibration, Counter, draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--roi", required=True)
    ap.add_argument("--model", default="models/vehicle_cnn.keras")
    ap.add_argument("--out", default=None, help="annotated video (.mp4)")
    ap.add_argument("--csv", default="results/counts.csv")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    roi = cv2.imread(a.roi, 0)
    c = Counter(Calibration(a.calibration), roi, classifier=clf.load_cnn(a.model), fps=fps)
    writer = None
    totals = Tally()
    seen = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        c.step(frame)
        for e in c.events[seen:]:
            totals[e["track_ref"].label()] += 1           # live label; refined again at the end
        seen = len(c.events)
        if a.out:
            if writer is None:
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            writer.write(draw(frame, c, totals))
    if writer:
        writer.release()
    events = c.finish()
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "exit", "class", "speed_kmh"])
        for e in events:
            w.writerow([f"{e['frame'] / fps:.2f}", e["line"], e["cls"],
                        "" if e["speed_kmh"] is None else f"{e['speed_kmh']:.1f}"])
    per = Tally((e["line"], e["cls"]) for e in events)
    print(f"{len(events)} vehicles counted ({a.csv})")
    for line in sorted({e["line"] for e in events}):
        print(f"  {line:>6}: " + ", ".join(f"{k} {per[(line, k)]}" for k in ("car", "motorcycle", "bus", "truck")))


if __name__ == "__main__":
    main()
