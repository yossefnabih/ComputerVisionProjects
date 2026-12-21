"""Define the parking bays for YOUR camera: click 4 corners per bay on the first frame.

Usage:  python draw_bays.py --video my_lot.mp4 --out my_bays.json
Keys:   left-click = add a corner (4 per bay) . u = undo last bay . s = save and quit . q = quit
"""
import argparse
import json

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="bays.json")
    args = ap.parse_args()
    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("cannot read the video")
    bays, cur = [], []

    def click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            cur.append([x, y])
            if len(cur) == 4:
                bays.append(list(cur))
                cur.clear()

    cv2.namedWindow("bays")
    cv2.setMouseCallback("bays", click)
    while True:
        vis = frame.copy()
        for i, b in enumerate(bays):
            cv2.polylines(vis, [np.int32(b)], True, (0, 255, 0), 2)
            cv2.putText(vis, str(i + 1), tuple(np.int32(np.mean(b, 0))), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        for p in cur:
            cv2.circle(vis, tuple(p), 4, (0, 0, 255), -1)
        cv2.imshow("bays", vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and bays:
            bays.pop()
        elif k == ord("s"):
            json.dump({"size": [frame.shape[1], frame.shape[0]], "bays": bays}, open(args.out, "w"))
            print(f"saved {len(bays)} bays to {args.out}")
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
