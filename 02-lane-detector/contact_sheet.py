"""Contact sheet for hand-checking: every Nth frame of a clip with the detected lane drawn.

Usage:  python contact_sheet.py --input videos/challenge.mp4 --step 10 [--night] --out results/sheet.jpg
Open the image and count the frames where the green area sits on the real lane.
"""
import argparse

import cv2
import numpy as np

import lanes
from detect import simulate_night


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--tile", type=int, default=320, help="tile width (px)")
    ap.add_argument("--night", action="store_true")
    args = ap.parse_args()
    cap, p, tr, tiles, i = cv2.VideoCapture(args.input), lanes.Params(), None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = simulate_night(f) if args.night else f
        tr = tr or lanes.LaneTracker(p, f.shape)
        state, _, _, _ = lanes.process_frame(f, tr, p)   # every frame, so the tracker state is real
        if i % args.step == 0:
            o = lanes.draw(f, state, p, tr.offset())
            o = cv2.resize(o, (args.tile, round(o.shape[0] * args.tile / o.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.putText(o, str(i), (args.tile - 60, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            tiles.append(o)
        i += 1
    while len(tiles) % args.cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + args.cols]) for r in range(0, len(tiles), args.cols)]
    cv2.imwrite(args.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"wrote {args.out} ({i} frames, {len(tiles)} tiles)")


if __name__ == "__main__":
    main()
