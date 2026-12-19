"""Run the lane detector on a video or an image.

Usage
    python detect.py --input videos/solidWhiteRight.mp4 --out results/solidWhiteRight_out.mp4
    python detect.py --input frame.jpg --out results/frame_out.jpg --debug
Options: --no-color-mask, --no-smoothing, --night (simulate a night drive), --warn 0.5
"""
import argparse
import os

import cv2
import numpy as np

import lanes


def simulate_night(img, rng=np.random.default_rng(0)):
    """Darken with a gamma curve, add headlight-style falloff and sensor noise."""
    h, w = img.shape[:2]
    lut = (255 * (np.arange(256) / 255) ** 2.2 * 0.55).astype(np.uint8)
    dark = cv2.LUT(img, lut).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    beam = np.clip(1.4 - 1.6 * np.hypot((xx - w / 2) / w, (yy - h) / h), 0.25, 1)
    dark = dark * beam[..., None] + rng.normal(0, 4, dark.shape)
    return np.clip(dark, 0, 255).astype(np.uint8)


def simulate_drift(img, t, period=150, amp=0.10):
    """Shift the frame sideways over time (like the car drifting across its lane).
    t = frame index. Pure translation, so the horizon stays where it is."""
    h, w = img.shape[:2]
    shift = amp * w * np.sin(2 * np.pi * t / period)
    M = np.float32([[1, 0, shift], [0, 1, 0]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))


def build_params(args):
    p = lanes.Params()
    p.color_mask = not args.no_color_mask
    if args.no_smoothing:
        p.alpha, p.hold_frames, p.max_jump_frac = 1.0, 0, 10.0
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-color-mask", action="store_true")
    ap.add_argument("--no-smoothing", action="store_true")
    ap.add_argument("--night", action="store_true", help="simulate night lighting on the input")
    ap.add_argument("--simulate-drift", action="store_true", help="slide the view sideways to test the warning")
    ap.add_argument("--warn", type=float, default=0.5, help="departure warning threshold (m)")
    ap.add_argument("--debug", action="store_true", help="draw the raw Hough segments too")
    args = ap.parse_args()
    p = build_params(args)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if args.input.lower().endswith((".jpg", ".jpeg", ".png")):
        img = cv2.imread(args.input)
        img = simulate_night(img) if args.night else img
        tr = lanes.LaneTracker(p, img.shape)
        state, _, kept, _ = lanes.process_frame(img, tr, p, debug=True)
        cv2.imwrite(args.out, lanes.draw(img, state, p, tr.offset(), args.warn, kept if args.debug else None))
        print("wrote", args.out)
        return

    cap = cv2.VideoCapture(args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    tr = lanes.LaneTracker(p, (h, w))
    n = both = warned = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = simulate_night(frame) if args.night else frame
        frame = simulate_drift(frame, n) if args.simulate_drift else frame
        state, _, kept, _ = lanes.process_frame(frame, tr, p, debug=args.debug)
        off = tr.offset()
        out.write(lanes.draw(frame, state, p, off, args.warn, kept))
        warned += off is not None and abs(off) >= args.warn
        n += 1
        both += state["left"] is not None and state["right"] is not None
    out.release()
    print(f"{n} frames, both lanes tracked in {both} ({100 * both / max(n, 1):.1f} %), "
          f"departure warning in {warned} frames -> {args.out}")


if __name__ == "__main__":
    main()
