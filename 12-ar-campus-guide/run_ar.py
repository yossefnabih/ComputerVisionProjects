"""Run the AR campus guide on a video file or a live camera.

Usage
    python run_ar.py --video data/seq1/video.mp4 --out results/ar_out.mp4
    python run_ar.py --video 0                      (webcam; press q to quit)
--calibration: your camera's K + distortion (default: my phone, Lab 8). For a webcam, calibrate it
first with any chessboard method and save the same JSON fields (K, dist, image_size).
"""
import argparse
import json

import cv2
import numpy as np

import ar


def hud(img, p):
    txt = "no sign in view" if p is None else (f"pose from {p['n_markers']} marker(s)" if not p["held"] else "markers hidden - holding pose")
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (25, 25, 25), -1)
    cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", help="write the result video here (otherwise show a window)")
    ap.add_argument("--calibration", default=None)
    args = ap.parse_args()
    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)
    ok, f = cap.read()
    if not ok:
        raise SystemExit("cannot read the video")
    if args.calibration:
        c = json.load(open(args.calibration))
        K, dist = np.array(c["K"]), np.array(c["dist"])
        sx, sy = f.shape[1] / c["image_size"][0], f.shape[0] / c["image_size"][1]
        K = K * [[sx], [sy], [1]]
    else:                                                        # rendered videos carry their own K
        meta = json.load(open(args.video.rsplit("/", 1)[0] + "/poses.json"))
        K, dist = np.array(meta["K"]), np.array(meta["dist"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    tr = ar.Tracker(K, dist, fps=fps)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, f.shape[1::-1]) if args.out else None
    tex = ar.panel_texture()
    n = 0
    while ok:
        p = tr.update(f)
        out = ar.draw_overlay(f, p["rvec"], p["tvec"], K, dist, tex) if p else f.copy()
        out = hud(out, p)
        if vw:
            vw.write(out)
        else:
            cv2.imshow("AR campus guide", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        ok, f = cap.read()
        n += 1
    if vw:
        vw.release()
        print(f"{n} frames -> {args.out}")


if __name__ == "__main__":
    main()
