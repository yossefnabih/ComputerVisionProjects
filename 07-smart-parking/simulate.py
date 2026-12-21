"""Simulate a fixed camera over a parking lot, with exact ground truth for every bay and frame.

What happens in the clip:
  * 24 bays in two rows; cars arrive along the aisle, turn into a bay, stay, and leave again
  * car colours include dark grey / black on grey asphalt and white (hard cases)
  * oil stains in some bays, pedestrians walking across the bays
  * slow daylight -> evening fade, drifting cloud shadows, sensor noise, JPEG-like blur

Outputs: <out>/lot.mp4, <out>/bays.json (bay polygons), <out>/ground_truth.npy (frames x bays, 0/1)
Usage:   python simulate.py --out data/seed1 --seed 1 --frames 2400
"""
import argparse
import json
import os

import cv2
import numpy as np

W, H = 1280, 720
BAY_W, BAY_H = 92, 175
N_PER_ROW = 12
X0 = (W - N_PER_ROW * BAY_W) // 2
ROW_Y = [60, H - 60 - BAY_H]                 # top row, bottom row
AISLE_Y = H // 2


def bay_polys():
    polys = []
    for r, y in enumerate(ROW_Y):
        for i in range(N_PER_ROW):
            x = X0 + i * BAY_W
            polys.append([[x, y], [x + BAY_W, y], [x + BAY_W, y + BAY_H], [x, y + BAY_H]])
    return polys


def asphalt(rng):
    base = rng.normal(105, 4) + cv2.GaussianBlur(rng.normal(0, 10, (H, W)).astype(np.float32), (0, 0), 1.2)
    base += cv2.GaussianBlur(rng.normal(0, 25, (H, W)).astype(np.float32), (0, 0), 40)      # large patches
    img = np.repeat(base[..., None], 3, 2) + np.array([2, 0, -2])
    for y in ROW_Y:                                                                         # bay lines
        for i in range(N_PER_ROW + 1):
            x = X0 + i * BAY_W
            cv2.line(img, (x, y), (x, y + BAY_H), (225, 225, 220), 4, cv2.LINE_AA)
        yy = y if y == ROW_Y[0] else y + BAY_H
        cv2.line(img, (X0, yy), (X0 + N_PER_ROW * BAY_W, yy), (225, 225, 220), 4, cv2.LINE_AA)
    for _ in range(7):                                                                      # oil stains
        b = rng.integers(0, 2 * N_PER_ROW)
        r, i = divmod(b, N_PER_ROW)
        cx, cy = X0 + i * BAY_W + BAY_W // 2 + rng.integers(-15, 15), ROW_Y[r] + BAY_H // 2 + rng.integers(-40, 40)
        stain = np.zeros((H, W), np.float32)
        cv2.ellipse(stain, (int(cx), int(cy)), (int(rng.integers(12, 28)), int(rng.integers(18, 40))),
                    float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)
        stain = cv2.GaussianBlur(stain, (0, 0), 5)
        img *= (1 - 0.35 * stain)[..., None]
    return img.astype(np.float32)


def car_sprite(rng):
    """Top-down car, 70 x 150 px, nose pointing up. Returns (BGR float, alpha)."""
    w, h = 70, 150
    palette = [(30, 30, 32), (60, 62, 66), (95, 97, 100), (235, 235, 238), (180, 180, 185),
               (40, 40, 150), (150, 60, 30), (40, 110, 50), (30, 160, 210), (110, 20, 20)]
    col = np.array(palette[rng.integers(len(palette))], np.float32) + rng.normal(0, 6, 3)
    img = np.zeros((h, w, 3), np.float32)
    a = np.zeros((h, w), np.float32)
    cv2.rectangle(a, (3, 3), (w - 4, h - 4), 1.0, -1)
    a = cv2.GaussianBlur(a, (0, 0), 1.5)
    img[:] = col
    glass = np.array([45, 40, 35], np.float32)
    cv2.rectangle(img, (10, 28), (w - 11, 50), glass.tolist(), -1)                 # windscreen
    cv2.rectangle(img, (12, 110), (w - 13, 124), glass.tolist(), -1)               # rear window
    roof = np.clip(col * 1.12 + 8, 0, 255)
    cv2.rectangle(img, (11, 52), (w - 12, 108), roof.tolist(), -1)                 # roof
    cv2.line(img, (10, 52), (10, 108), (col * 0.7).tolist(), 2)
    cv2.line(img, (w - 11, 52), (w - 11, 108), (col * 0.7).tolist(), 2)
    cv2.rectangle(img, (0, 40), (4, 48), (col * 0.8).tolist(), -1)                 # mirrors
    cv2.rectangle(img, (w - 5, 40), (w - 1, 48), (col * 0.8).tolist(), -1)
    cv2.rectangle(img, (8, 4), (20, 9), (200, 220, 230), -1)                        # headlights
    cv2.rectangle(img, (w - 21, 4), (w - 9, 9), (200, 220, 230), -1)
    cv2.rectangle(img, (8, h - 9), (20, h - 5), (40, 40, 170), -1)                  # tail lights
    cv2.rectangle(img, (w - 21, h - 9), (w - 9, h - 5), (40, 40, 170), -1)
    return img, a


def _clip(x0, y0, S):
    """Canvas and patch slices for an S x S patch whose top-left corner is at (x0, y0)."""
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x0 + S), min(H, y0 + S)
    if cx0 >= cx1 or cy0 >= cy1:
        return None
    return (slice(cy0, cy1), slice(cx0, cx1)), (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))


def paste(canvas, shadow, sprite, alpha, cx, cy, angle, sun=(9, 7)):
    """Rotate the sprite by angle (deg) around its centre and paste it centred at (cx, cy),
    with a soft shadow offset by the sun direction."""
    h, w = alpha.shape
    S = int(np.hypot(h, w)) + 4
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += [(S - w) / 2, (S - h) / 2]
    spr = cv2.warpAffine(sprite, M, (S, S))
    al = cv2.warpAffine(alpha, M, (S, S))
    x0, y0 = int(cx - S / 2), int(cy - S / 2)
    sh = _clip(x0 + sun[0], y0 + sun[1], S)
    if sh:
        (cy_, cx_), (py, px) = sh
        shadow[cy_, cx_] = np.maximum(shadow[cy_, cx_], 0.45 * cv2.GaussianBlur(al, (0, 0), 4)[py, px])
    c = _clip(x0, y0, S)
    if c:
        (cy_, cx_), (py, px) = c
        a = al[py, px][..., None]
        canvas[cy_, cx_] = canvas[cy_, cx_] * (1 - a) + spr[py, px] * a


class Car:
    """Arrive along the aisle -> turn into the bay -> park -> leave the same way."""
    def __init__(self, rng, bay, t0, stay):
        self.sprite, self.alpha = car_sprite(rng)
        self.bay, self.t0, self.stay = bay, t0, stay
        self.drive, self.turn = 45, 25
        self.from_left = rng.random() < 0.5

    def pose(self, t, bays):
        """(cx, cy, angle) at frame t, or None when off screen."""
        p = np.array(bays[self.bay], float)
        bx, by = p[:, 0].mean(), p[:, 1].mean()
        top = by < AISLE_Y
        entry_x = -100 if self.from_left else W + 100
        T1, T2 = self.drive, self.drive + self.turn
        T3 = T2 + self.stay
        T4, T5 = T3 + self.turn, T3 + self.turn + self.drive
        dt = t - self.t0
        park_angle = 0 if top else 180
        aisle_angle = -90 if self.from_left else 90
        if dt < 0 or dt >= T5:
            return None
        if dt < T1:                                   # driving along the aisle
            f = dt / T1
            return entry_x + (bx - entry_x) * f, AISLE_Y, aisle_angle
        if dt < T2:                                   # turning in
            f = (dt - T1) / self.turn
            return bx, AISLE_Y + (by - AISLE_Y) * f, aisle_angle + (park_angle - aisle_angle) * f
        if dt < T3:
            return bx, by, park_angle
        if dt < T4:                                   # backing out
            f = (dt - T3) / self.turn
            return bx, by + (AISLE_Y - by) * f, park_angle + (-aisle_angle - park_angle) * f
        f = (dt - T4) / self.drive                    # leaving the other way
        exit_x = W + 100 if self.from_left else -100
        return bx + (exit_x - bx) * f, AISLE_Y, -aisle_angle

    def occupies(self, t, bays):
        """Ground truth: the bay counts as occupied while the car's centre is inside it."""
        ps = self.pose(t, bays)
        if ps is None:
            return False
        return cv2.pointPolygonTest(np.float32(bays[self.bay]), (float(ps[0]), float(ps[1])), False) >= 0


def schedule(rng, n_frames, n_bays):
    """Each bay alternates empty / occupied with random durations; about half start occupied
    (those cars are already parked at frame 0)."""
    cars = []
    for b in range(n_bays):
        t = -int(rng.integers(100, 600)) if rng.random() < 0.55 else int(rng.integers(0, 400))
        while t < n_frames:
            stay = int(rng.integers(250, 1100))
            cars.append(Car(rng, b, t, stay))
            t += 2 * 70 + stay + int(rng.integers(80, 700))
    return cars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/seed1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    bays = bay_polys()
    json.dump({"size": [W, H], "bays": bays}, open(os.path.join(args.out, "bays.json"), "w"))
    ground = asphalt(rng)
    cars = schedule(rng, args.frames, len(bays))
    walkers = [dict(t0=int(rng.integers(0, args.frames)), x=float(rng.uniform(X0, X0 + N_PER_ROW * BAY_W)),
                    dir=rng.choice([-1, 1]), speed=float(rng.uniform(3, 6)),
                    col=rng.integers(20, 230, 3).tolist()) for _ in range(30)]
    # cloud shadows: a large smooth random field that drifts across the lot
    clouds = cv2.GaussianBlur(rng.normal(0, 1, (H * 2, W * 3)).astype(np.float32), (0, 0), 90)
    clouds = np.clip((clouds - clouds.mean()) / clouds.std(), -3, 3)
    vw = cv2.VideoWriter(os.path.join(args.out, "lot.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    gt = np.zeros((args.frames, len(bays)), np.uint8)
    for t in range(args.frames):
        frame = ground.copy()
        shadow = np.zeros((H, W), np.float32)
        for c in cars:
            ps = c.pose(t, bays)
            if ps is not None:
                paste(frame, shadow, c.sprite, c.alpha, *ps)
                if c.occupies(t, bays):
                    gt[t, c.bay] = 1
        for w_ in walkers:                                        # pedestrians crossing the rows
            dt = t - w_["t0"]
            if 0 <= dt < 160:
                y = (ROW_Y[0] - 20 + w_["speed"] * dt) if w_["dir"] > 0 else (ROW_Y[1] + BAY_H + 20 - w_["speed"] * dt)
                cv2.circle(frame, (int(w_["x"]), int(y)), 9, w_["col"], -1, cv2.LINE_AA)
                cv2.circle(frame, (int(w_["x"]), int(y)), 5, (40, 30, 25), -1, cv2.LINE_AA)
                cv2.circle(shadow, (int(w_["x"]) + 6, int(y) + 5), 9, 0.4, -1, cv2.LINE_AA)
        frame *= (1 - shadow)[..., None]
        ox = int(t * 0.9) % (W * 2)
        cloud = clouds[H // 2:H // 2 + H, ox:ox + W]
        light = (1.0 - 0.55 * t / args.frames) * (1 - 0.22 * np.clip(cloud, 0, None))  # day -> evening
        frame = frame * light[..., None] + np.array([0, 4, 10]) * (t / args.frames)    # warmer evening light
        frame += rng.normal(0, 3 + 4 * t / args.frames, frame.shape)                   # more noise when darker
        vw.write(np.clip(frame, 0, 255).astype(np.uint8))
    vw.release()
    np.save(os.path.join(args.out, "ground_truth.npy"), gt)
    changes = int(np.abs(np.diff(gt.astype(int), axis=0)).sum())
    print(f"wrote {args.out}: {args.frames} frames, {len(bays)} bays, {len(cars)} car visits, "
          f"{changes} occupancy changes, mean occupancy {gt.mean():.0%}")


if __name__ == "__main__":
    main()
