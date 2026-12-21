"""Build the labelled vehicle-crop set for the classifier from the TRAINING clip only.

The crops are cut from MOG2 detections (exactly what the classifier sees at run time), and each
detection is labelled by the ground-truth vehicle it overlaps (IoU >= 0.5). Detections that cover
two vehicles (second-best IoU >= 0.25) are skipped. Also saves geometric features for the
size-only baseline: box area and height in square metres / metres at the box's ground position.

Usage:  python make_crops.py --clip data/seed1 --out data/crops_seed1.npz
"""
import argparse

import cv2
import numpy as np

from counter import Calibration, Detector, crop_box, geometry, iou


def collect(clip, every=3, warmup=100):
    cal = Calibration(f"{clip}/calibration.json")
    roi = cv2.imread(f"{clip}/roi.png", 0)
    det = Detector(roi)
    gt = dict(np.load(f"{clip}/boxes.npz"))                      # load once (npz decompresses on every access)
    by_frame = {}
    for k, f in enumerate(gt["frame"]):
        by_frame.setdefault(int(f), []).append(k)
    cap = cv2.VideoCapture(f"{clip}/junction.mp4")
    X, G, y, ids = [], [], [], []
    f = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        boxes, _ = det(frame)
        if f < warmup or f % every:
            continue
        idx = by_frame.get(f, [])
        for b in boxes:
            if not idx:
                break
            s = sorted(((iou(b, gt["box"][k]), k) for k in idx), reverse=True)
            if s[0][0] < 0.5 or (len(s) > 1 and s[1][0] >= 0.25):
                continue
            c = crop_box(frame, b)
            if c is None:
                continue
            X.append(c)
            G.append(geometry(cal, b))
            y.append(int(gt["cls"][s[0][1]]))
            ids.append(int(gt["id"][s[0][1]]))
    return np.array(X), np.array(G, np.float32), np.array(y), np.array(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="data/seed1")
    ap.add_argument("--out", default="data/crops_seed1.npz")
    a = ap.parse_args()
    X, G, y, ids = collect(a.clip)
    np.savez_compressed(a.out, X=X, G=G, y=y, ids=ids)
    print(f"{len(y)} crops from {len(set(ids))} vehicles; per class:", np.bincount(y, minlength=4))


if __name__ == "__main__":
    main()
