"""Render a hand-held phone video of the campus sign, with the exact camera pose per frame.

Camera = my phone (Lab 8 K + lens distortion, scaled to 720 x 960). The phone sweeps left/right
(+/-35 deg) and up/down, moves closer and further (380-720 mm), shakes a little (hand tremor),
has motion blur, and a hand passes in front of the sign for a while.

Outputs: <out>/video.mp4 and <out>/poses.json (per frame: rvec, tvec world->camera; hand covering?)
Usage:   python render_sequence.py --out data/seq1 --seed 1 --frames 180
"""
import argparse
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = 0.6                                    # 1200 x 1600 calibration -> 720 x 960 video


def camera():
    c = json.load(open(os.path.join(HERE, "calibration.json")))
    K = np.array(c["K"]) * [[SCALE], [SCALE], [1]]
    W, H = round(c["image_size"][0] * SCALE), round(c["image_size"][1] * SCALE)
    return K, np.array(c["dist"]), W, H


def look_at(cam, target, roll):
    f = (target - cam) / np.linalg.norm(target - cam)
    r = np.cross(f, [0, 1.0, 0])
    r /= np.linalg.norm(r)
    dn = np.cross(f, r)
    R = np.stack([r, dn, f])
    c, s = np.cos(roll), np.sin(roll)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R          # world -> camera


def smooth_noise(rng, n, sigma, smooth):
    x = rng.normal(0, 1, n + 4 * smooth)
    k = np.exp(-0.5 * (np.arange(-2 * smooth, 2 * smooth + 1) / smooth) ** 2)
    y = np.convolve(x, k / np.sqrt((k ** 2).sum()), "same")[2 * smooth:2 * smooth + n]
    return sigma * y


def trajectory(rng, n, fps):
    t = np.arange(n) / fps
    ph = rng.uniform(0, 2 * np.pi, 4)
    yaw = np.radians(35) * np.sin(2 * np.pi * 0.11 * t + ph[0])
    pitch = np.radians(14) * np.sin(2 * np.pi * 0.17 * t + ph[1])
    dist = 550 + 170 * np.sin(2 * np.pi * 0.08 * t + ph[2])
    roll = np.radians(6) * np.sin(2 * np.pi * 0.13 * t + ph[3])
    # hand tremor: ~0.3 deg rotation and ~2 mm translation jitter (8-12 Hz-ish, low-pass)
    tremor_r = np.stack([smooth_noise(rng, n, np.radians(0.3), 2) for _ in range(3)], 1)
    tremor_t = np.stack([smooth_noise(rng, n, 2.0, 2) for _ in range(3)], 1)
    poses = []
    for i in range(n):
        cam = dist[i] * np.array([np.sin(yaw[i]) * np.cos(pitch[i]), np.sin(pitch[i]), np.cos(yaw[i]) * np.cos(pitch[i])])
        cam = cam + tremor_t[i]
        R = look_at(cam, np.array([0, 15.0, 0]), roll[i])
        R = cv2.Rodrigues(tremor_r[i])[0] @ R
        poses.append((R, cam))
    return poses


def render(R, cam, K, dist, W, H, poster, wall_seed):
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    n = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d = np.c_[n, np.ones(len(n))] @ R                                 # world directions
    t = -cam[2] / d[:, 2]
    P = cam + d * t[:, None]
    meta, tex = poster
    pw, ph = meta["poster_mm"]
    bx, by = meta["board_centre_mm"]
    u = (pw / 2 + P[:, 0] - bx)
    v = (ph / 2 - (P[:, 1] + by))
    on = (u >= 0) & (u < pw) & (v >= 0) & (v < ph) & (t > 0)
    px = 4
    col = np.empty((len(P), 3), np.float32)
    # painted wall with a little texture
    rng = np.random.default_rng(wall_seed)
    base = np.array([175, 190, 200], np.float32)
    col[:] = base * (1 + 0.03 * np.sin(P[:, 0] / 9.0) * np.sin(P[:, 1] / 13.0))[:, None]
    uu = np.clip((u[on] * px).astype(int), 0, tex.shape[1] - 1)
    vv = np.clip((v[on] * px).astype(int), 0, tex.shape[0] - 1)
    col[on] = tex[vv, uu]
    # light: gentle gradient across the wall
    shade = 1 - 0.18 * np.clip((P[:, 0] + 400) / 800, 0, 1) - 0.08 * np.clip((P[:, 1] + 300) / 600, 0, 1)
    return (col * shade[:, None]).reshape(H, W, 3)


def draw_hand(img, cx, cy, s):
    """A simple hand silhouette (palm + 4 fingers + thumb), soft-edged, skin-coloured."""
    m = np.zeros(img.shape[:2], np.float32)
    cv2.ellipse(m, (int(cx), int(cy)), (int(70 * s), int(85 * s)), 0, 0, 360, 1, -1, cv2.LINE_AA)
    for k, dx in enumerate((-50, -17, 17, 50)):
        L = (150, 175, 165, 130)[k] * s
        cv2.line(m, (int(cx + dx * s), int(cy - 50 * s)), (int(cx + dx * 1.15 * s), int(cy - 50 * s - L)), 1, int(30 * s), cv2.LINE_AA)
    cv2.line(m, (int(cx + 60 * s), int(cy + 20 * s)), (int(cx + 140 * s), int(cy - 40 * s)), 1, int(32 * s), cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 2)[..., None]
    skin = np.array([120, 150, 205], np.float32)
    yy = np.linspace(0.85, 1.1, img.shape[0])[:, None, None]
    return img * (1 - m) + skin * yy * m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/seq1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    K, dist, W, H = camera()
    meta = json.load(open(os.path.join(HERE, "poster", "poster.json")))
    tex = cv2.imread(os.path.join(HERE, "poster", "poster.png")).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 0.6)
    os.makedirs(args.out, exist_ok=True)
    poses = trajectory(rng, args.frames + 2, args.fps)
    vw = cv2.VideoWriter(os.path.join(args.out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    hand_start, hand_len = int(args.frames * 0.4), int(args.frames * 0.25)
    out = []
    for i in range(args.frames):
        # motion blur: average 3 sub-frame renders between this pose and the next
        acc = np.zeros((H, W, 3), np.float32)
        for a in (0.0, 0.33, 0.66):
            R0, c0 = poses[i]
            R1, c1 = poses[i + 1]
            rv = cv2.Rodrigues(R0)[0] * (1 - a) + cv2.Rodrigues(R1)[0] * a
            acc += render(cv2.Rodrigues(rv)[0], c0 * (1 - a) + c1 * a, K, dist, W, H, (meta, tex), args.seed)
        img = acc / 3
        hand = hand_start <= i < hand_start + hand_len
        if hand:                                        # the hand slides in from the right and back out
            f = (i - hand_start) / hand_len
            cx = W * (1.15 - 0.9 * np.sin(np.pi * f))
            img = draw_hand(img, cx, H * 0.62, 1.25)
        img = img * rng.uniform(0.97, 1.03) + rng.normal(0, 2.5, img.shape)
        img = cv2.imdecode(cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])[1], 1)
        vw.write(img)
        R, cam = poses[i]
        out.append(dict(rvec=cv2.Rodrigues(R)[0].ravel().tolist(), tvec=(-R @ cam).tolist(), hand=bool(hand)))
    vw.release()
    json.dump(dict(K=K.tolist(), dist=dist.tolist(), size=[W, H], fps=args.fps, frames=out),
              open(os.path.join(args.out, "poses.json"), "w"))
    print(f"wrote {args.out}: {args.frames} frames {W}x{H}")


if __name__ == "__main__":
    main()
