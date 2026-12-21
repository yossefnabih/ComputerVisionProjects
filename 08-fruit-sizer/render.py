"""Ray-trace synthetic test photos with EXACT ground-truth fruit sizes.

The camera is my real phone camera (K and lens distortion from Lab 8), so every pixel is generated
through the same lens model the measurement pipeline later inverts. Fruit are spheroids lying on
the table (a sphere when both semi-axes are equal):
    orange / apple / tomato / lime  ~ spheres,   lemon / egg ~ elongated spheroids
with procedural skin textures, diffuse + specular shading, cast shadows and contact shadows.

Outputs: <out>/img_XX.jpg and <out>/ground_truth.json (per fruit: type, length and width in mm)
Usage:   python render.py --n 40 --out examples/renders --seed 8
"""
import argparse
import json
import os

import cv2
import numpy as np

CAL = json.load(open(os.path.join(os.path.dirname(__file__) or ".", "calibration.json")))
K, DIST = np.array(CAL["K"]), np.array(CAL["dist"])
W, H = CAL["image_size"]
MAT = json.load(open(os.path.join(os.path.dirname(__file__) or ".", "mat", "mat.json")))

# type: (semi-major a range, semi-minor b range) in mm, base colour (BGR), texture style
FRUIT = {
    "orange": ((34, 42), None, (20, 120, 240), "dimples"),
    "apple": ((32, 40), None, (40, 40, 190), "streaks"),
    "tomato": ((28, 36), None, (35, 45, 215), "gloss"),
    "lime": ((24, 29), None, (40, 160, 90), "dimples"),
    "lemon": ((38, 46), (27, 32), (40, 215, 240), "dimples"),
    "egg": ((28, 32), (21, 23), (170, 200, 225), "plain"),
}


def rays():
    """Unit ray directions (camera frame) for every pixel, through the real lens distortion."""
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, K, DIST).reshape(-1, 2)
    d = np.c_[n, np.ones(len(n))]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def look_at(cam, target, roll=0.0):
    f = (target - cam) / np.linalg.norm(target - cam)
    up = np.array([0, 0, 1.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    dn = np.cross(f, r)
    R = np.stack([r, dn, f])                   # rows: camera x (right), y (down), z (forward) in world
    c, s = np.cos(roll), np.sin(roll)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R


def noise3(q, freq, seed):
    """Cheap smooth 3-D noise on unit-sphere coordinates (sum of random sinusoids)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(q))
    for _ in range(6):
        k = rng.normal(0, 1, 3)
        k = k / np.linalg.norm(k) * freq * rng.uniform(0.7, 1.3)
        out += np.sin(q @ k + rng.uniform(0, 2 * np.pi))
    return out / 6


def skin(kind, q, seed):
    base = np.array(FRUIT[kind][2], float)
    style = FRUIT[kind][3]
    col = np.tile(base, (len(q), 1))
    if style == "dimples":
        col *= (1 + 0.07 * noise3(q, 60, seed) + 0.04 * noise3(q, 8, seed + 1))[:, None]
    elif style == "streaks":
        ang = np.arctan2(q[:, 1], q[:, 0])
        mix = np.clip(0.5 + 0.5 * np.sin(14 * ang + 3 * noise3(q, 5, seed)), 0, 1) * (0.6 - 0.4 * q[:, 2])
        col = col * (1 - mix[:, None] * 0.6) + np.array([60, 200, 230]) * (mix[:, None] * 0.6)
    elif style == "gloss":
        calyx = (q[:, 2] > 0.93) & (np.sin(5 * np.arctan2(q[:, 1], q[:, 0])) > -0.2)
        col[calyx] = [40, 120, 50]
    else:
        col *= (1 + 0.03 * noise3(q, 20, seed))[:, None]
    if kind in ("apple", "orange", "lime"):
        col[q[:, 2] > 0.985] *= 0.5                  # stem / navel spot
    return col


def wood(x, y, seed):
    """Table: fine wood grain (long thin stripes, gently bent) + a few broad tone variations."""
    rng = np.random.default_rng(seed)
    base = np.array([62, 98, 140]) + rng.integers(-15, 15, 3)
    bend = 6 * np.sin(y / 230.0 + rng.uniform(0, 6)) + 3 * np.sin(y / 90.0)
    grain = 0.5 * np.sin((x + bend) / 1.3) + 0.35 * np.sin((x + 1.7 * bend) / 3.1) + 0.15 * np.sin(x / 11.0)
    tone = 0.06 * np.sin(x / 70.0 + 1.0) * np.sin(y / 150.0)
    return base[None] * (1 + 0.07 * grain + tone)[:, None]


def mat_texture():
    img = cv2.imread(os.path.join(os.path.dirname(__file__) or ".", "mat", "mat.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def render(rng, fruits, cam, target, light, mat_img, seed):
    R = look_at(cam, target, roll=rng.uniform(-0.08, 0.08))
    d = rays() @ R                                  # world-frame ray directions (R rows = cam axes)
    O = cam
    n = len(d)
    t_best = np.full(n, np.inf)
    hit = np.full(n, -1)                            # -1 = table/mat, k = fruit k
    t_plane = np.where(d[:, 2] < -1e-6, -O[2] / d[:, 2], np.inf)
    t_best = t_plane.copy()
    locals_ = []
    for k, f in enumerate(fruits):
        c, th, a, b = f["center"], f["theta"], f["a"], f["b"]
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        S = np.array([a, b, b])
        o = (Rz.T @ (O - c)) / S
        dd = (d @ Rz) / S
        A = (dd * dd).sum(1)
        B = 2 * (dd @ o)
        C = o @ o - 1
        disc = B * B - 4 * A * C
        ok = disc > 0
        t = np.full(n, np.inf)
        t[ok] = (-B[ok] - np.sqrt(disc[ok])) / (2 * A[ok])
        closer = (t > 0) & (t < t_best)
        t_best[closer] = t[closer]
        hit[closer] = k
        locals_.append((Rz, S, c))
    sky = ~np.isfinite(t_best)                      # rays that miss the table (above the horizon)
    t_best[sky] = 1e4
    P = O + d * t_best[:, None]
    col = np.zeros((n, 3))
    col[sky] = [150, 160, 170]                      # far wall
    L = light / np.linalg.norm(light)
    # --- table / mat
    m = (hit == -1) & ~sky
    x, y = P[m, 0], P[m, 1]
    mw, mh = MAT["size_mm"]
    on_mat = (np.abs(x) < mw / 2) & (np.abs(y) < mh / 2)
    sx = (x + mw / 2) / mw * (mat_img.shape[1] - 1)
    sy = (mh / 2 - y) / mh * (mat_img.shape[0] - 1)
    v = mat_img[np.clip(sy, 0, mat_img.shape[0] - 1).astype(int), np.clip(sx, 0, mat_img.shape[1] - 1).astype(int)]
    paper = np.array([238, 242, 245]) * (v[:, None] / 255.0)
    c_plane = np.where(on_mat[:, None], paper, wood(x, y, seed))
    # cast shadows (shadow ray to the light) and contact shadows
    shade = np.full(len(x), 1.0)
    Pp = P[m]
    for (Rz, S, c) in locals_:
        o = ((Pp - c) @ Rz) / S
        dd = (L @ Rz) / S
        A = dd @ dd
        B = 2 * (o @ dd)
        C = (o * o).sum(1) - 1
        disc = B * B - 4 * A * C
        blocked = (disc > 0) & ((-B + np.sqrt(np.maximum(disc, 0))) > 0)
        shade[blocked] *= 0.55
        r = np.sqrt((o[:, 0]) ** 2 + (o[:, 1]) ** 2)
        shade *= 1 - 0.45 * np.exp(-np.maximum(r - 0.95, 0) * 6)
    col[m] = c_plane * (0.45 + 0.55 * max(L[2], 0.2)) * shade[:, None]
    # --- fruit
    for k, f in enumerate(fruits):
        mk = hit == k
        if not mk.any():
            continue
        Rz, S, c = locals_[k]
        q = ((P[mk] - c) @ Rz) / S                  # point on the unit sphere
        nrm = (q / S) @ Rz.T
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        base = skin(f["type"], q, seed + k)
        diff = np.clip(nrm @ L, 0, 1)
        view = -d[mk]
        h = (L + view) / np.linalg.norm(L + view, axis=1, keepdims=True)
        gloss = 60 if f["type"] in ("tomato", "apple") else 25
        spec = np.clip((nrm * h).sum(1), 0, 1) ** gloss * (0.6 if gloss == 60 else 0.25)
        col[mk] = base * (0.32 + 0.68 * diff)[:, None] + 255 * spec[:, None]
    img = col.reshape(H, W, 3)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.7)
    img += rng.normal(0, rng.uniform(1.5, 4), img.shape)
    img = np.clip(img * rng.uniform(0.85, 1.1), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(82, 95))])[1], 1), R


def project(R, cam, X):
    rv, _ = cv2.Rodrigues(R)
    p, _ = cv2.projectPoints(np.float64(X).reshape(-1, 1, 3), rv, -R @ cam, K, DIST)
    return p.reshape(-1, 2)


def sample_scene(rng):
    kinds = list(FRUIT)
    for _ in range(200):
        n = int(rng.integers(2, 4))
        fruits = []
        for _ in range(n):
            kind = kinds[rng.integers(len(kinds))]
            ar, br = FRUIT[kind][0], FRUIT[kind][1]
            a = rng.uniform(*ar)
            b = rng.uniform(*br) if br else a
            # place on the mat away from the markers and from the other fruit
            for _ in range(100):
                cx, cy = rng.uniform(-55, 55), rng.uniform(-90, 90)
                if all(np.hypot(cx - g["center"][0], cy - g["center"][1]) > a + g["a"] + 12 for g in fruits):
                    break
            else:
                continue
            fruits.append(dict(type=kind, a=a, b=b, theta=float(rng.uniform(0, np.pi)),
                               center=np.array([cx, cy, b])))
        if len(fruits) >= 2:
            return fruits
    raise RuntimeError("could not place fruit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="examples/renders")
    ap.add_argument("--seed", type=int, default=8)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    mat_img = mat_texture()
    corners = np.array([c for cs in MAT["markers"].values() for c in cs], float)
    gt = {}
    i = 0
    while i < args.n:
        fruits = sample_scene(rng)
        tilt = np.radians(rng.uniform(10, 45))
        az = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(380, 520)
        target = np.array([rng.uniform(-15, 15), rng.uniform(-25, 25), 0])
        cam = target + dist * np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
        R = look_at(cam, target)
        # every fruit and at least 2 markers fully in view
        pts = [project(R, cam, f["center"] + np.array([0, 0, 0])) for f in fruits]
        mk = project(R, cam, corners).reshape(4, 4, 2)
        inside = lambda p: ((p > 40) & (p < [W - 40, H - 40])).all()
        if not all(inside(p) for p in pts) or sum(inside(m) for m in mk) < 2:
            continue
        light = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(1.2, 3)])
        img, _ = render(rng, fruits, cam, target, light, mat_img, int(rng.integers(1e6)))
        name = f"img_{i:02d}.jpg"
        cv2.imwrite(os.path.join(args.out, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        gt[name] = dict(camera_tilt_deg=round(float(np.degrees(tilt)), 1), camera_distance_mm=round(float(dist), 1),
                        fruits=[dict(type=f["type"], length_mm=round(2 * f["a"], 2), width_mm=round(2 * f["b"], 2),
                                     center_mm=[round(float(v), 2) for v in f["center"][:2]]) for f in fruits])
        print(name, [f["type"] for f in fruits], flush=True)
        i += 1
    json.dump(gt, open(os.path.join(args.out, "ground_truth.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
