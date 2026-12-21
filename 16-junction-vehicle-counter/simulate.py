"""Simulate a fixed pole camera over a signalised 4-way junction, with exact ground truth.

What happens in the clip:
  * a 4-arm junction, 2 lanes each way, right-hand traffic, traffic lights with queues at red
  * cars, motorcycles, buses and trucks (shaded 3D bodies with cast shadows) going straight,
    turning left and right; car-following, so vehicles queue and bunch up
  * oblique view from a 22 m pole on one corner, so far vehicles are small and near ones overlap
  * drifting cloud light, sensor noise, slight pole sway, video compression

Outputs: <out>/junction.mp4
         <out>/ground_truth.json   every vehicle: class, route, exit line and frame it crossed it
         <out>/boxes.npz           per-frame image boxes, classes, ground positions and speeds
         <out>/calibration.json    4 road-marking corners in the image and in metres (what you would
                                   measure on site) and the counting lines in metres
         <out>/roi.png             the carriageway mask (on a real camera you draw it once)
Usage:   python simulate.py --out data/seed1 --seed 1 --seconds 180   (seed 1 = training clip, seeds 2 and 3 = held-out test clips)
"""
import argparse
import json
import os

import cv2
import numpy as np

W, H, FPS = 960, 540, 25
CLASSES = ["car", "motorcycle", "bus", "truck"]
MIX = [0.62, 0.16, 0.08, 0.14]
HALF = 7.0                      # half road width (2 lanes x 3.5 m)
STOP = 9.5                      # stop line distance from the centre
EXIT = 15.0                     # counting lines, on the outgoing lanes
REACH = 75.0                    # how far the arms are simulated

# ---------------------------------------------------------------- camera


def camera(rng):
    C = np.array([-30.0, -18.0, 22.0]) + rng.normal(0, 0.3, 3)
    target = np.array([2.0, 2.0, 0.0])
    f = (target - C) / np.linalg.norm(target - C)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)                                     # image "down"
    R = np.stack([r, d, f])                                # world -> camera
    K = np.array([[820.0, 0, W / 2], [0, 820.0, H / 2], [0, 0, 1]])
    return K, R, -R @ C, C


def project(P, K, R, t):
    Pc = P @ R.T + t
    z = np.maximum(Pc[:, 2], 0.5)
    return np.stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]], 1), Pc[:, 2]


def ground_homography(K, R, t):
    """Ground plane (x, y, 0) in metres -> image pixels."""
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return Hm / Hm[2, 2]

# ---------------------------------------------------------------- road and routes


def rot(p, k):
    """Rotate ground points by k x 90 degrees (approach from the south -> other arms)."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
    p = np.atleast_2d(p)
    return np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]], 1)


def arc(cx, cy, r, a0, a1, n=40):
    a = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def routes():
    """Lane routes for traffic coming from the south (northbound), rotated to the 4 arms.
    Returns list of dicts: arm, lane, turn, points (N x 2, ~0.25 m apart), s of the stop line."""
    base = []
    for lane, x in ((0, 1.75), (1, 5.25)):
        approach = np.stack([np.full(60, x), np.linspace(-REACH, -STOP, 60)], 1)
        base.append((lane, "straight", np.vstack([approach, np.stack([np.full(60, x), np.linspace(-STOP, REACH, 60)], 1)])))
    # right turn from the outer lane into the outer eastbound lane (y = -5.25)
    r = arc(STOP, -STOP, STOP - 5.25, np.pi, np.pi / 2)
    base.append((1, "right", np.vstack([np.stack([np.full(60, 5.25), np.linspace(-REACH, -STOP, 60)], 1), r,
                                        np.stack([np.linspace(STOP, REACH, 60), np.full(60, -5.25)], 1)])))
    # left turn from the inner lane into the inner westbound lane (y = 1.75)
    l = arc(-STOP, -STOP, STOP + 1.75, 0, np.pi / 2)
    base.append((0, "left", np.vstack([np.stack([np.full(60, 1.75), np.linspace(-REACH, -STOP, 60)], 1), l,
                                       np.stack([np.linspace(-STOP, -REACH, 60), np.full(60, 1.75)], 1)])))
    out = []
    for k in range(4):
        for lane, turn, pts in base:
            p = resample(rot(pts, k))
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            stop_s = REACH - STOP
            out.append(dict(arm=k, lane=lane, turn=turn, pts=p, s=s, stop_s=stop_s))
    return out


def resample(p, step=0.25):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    p, d = p[keep], d[keep]
    s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1)


def exit_lines():
    """Counting lines across the OUTGOING half of each arm (free-flowing, no queues).
    Arm k's outgoing lanes are where traffic leaves towards arm k; south arm = y < 0, x in [-7, 0]."""
    base = np.array([[-HALF, -EXIT], [0.0, -EXIT]])
    names = ["south", "east", "north", "west"]
    return {names[k]: rot(base, k) for k in range(4)}

# ---------------------------------------------------------------- ground texture


def ground_texture(rng, ppm=10):
    """Top-down texture of the area [-L, L]^2 at ppm pixels per metre."""
    L = 80
    n = 2 * L * ppm
    yy, xx = np.mgrid[0:n, 0:n]
    X, Y = xx / ppm - L, L - yy / ppm
    road = (np.abs(X) <= HALF) | (np.abs(Y) <= HALF)
    walk = ~road & ((np.abs(X) <= HALF + 4) | (np.abs(Y) <= HALF + 4))
    noise = cv2.GaussianBlur(rng.normal(0, 1, (n // 4, n // 4)).astype(np.float32), (0, 0), 6)
    noise = cv2.resize(noise, (n, n))
    fine = rng.normal(0, 6, (n, n)).astype(np.float32)
    img = np.zeros((n, n, 3), np.float32)
    img[...] = np.array([100, 104, 106]) + (noise * 22 + fine)[..., None]                 # asphalt
    img[walk] = (np.array([150, 160, 168]) + fine[walk, None] * 0.6)                  # pavements
    lot = ~road & ~walk
    img[lot] = np.array([120, 158, 172]) + (noise[lot] * 30)[:, None] + fine[lot, None]   # dusty ground
    paint = np.zeros((n, n), bool)
    arm = road & ((np.abs(X) > STOP) | (np.abs(Y) > STOP))
    on_ns = np.abs(X) <= HALF
    dash = (np.mod(Y, 6) < 3)
    dash_x = (np.mod(X, 6) < 3)
    paint |= arm & on_ns & (np.abs(Y) > STOP) & (np.abs(np.abs(X) - 3.5) < 0.08) & dash
    paint |= arm & ~on_ns & (np.abs(np.abs(Y) - 3.5) < 0.08) & dash_x
    paint |= arm & on_ns & (np.abs(Y) > STOP) & (np.abs(X) < 0.12)
    paint |= arm & ~on_ns & (np.abs(Y) < 0.12)
    # stop lines on the incoming halves, zebra crossings behind them
    paint |= on_ns & (np.abs(np.abs(Y) - STOP) < 0.25) & (X * np.sign(-Y) > 0) & (np.abs(X) < HALF)
    paint |= ~on_ns & (np.abs(np.abs(X) - STOP) < 0.25) & (Y * np.sign(X) > 0) & (np.abs(Y) < HALF)
    zebra_ns = on_ns & (np.abs(Y) > STOP + 0.8) & (np.abs(Y) < STOP + 3.8) & (np.mod(X, 1.2) < 0.6)
    zebra_ew = (np.abs(Y) <= HALF) & (np.abs(X) > STOP + 0.8) & (np.abs(X) < STOP + 3.8) & (np.mod(Y, 1.2) < 0.6)
    paint |= zebra_ns | zebra_ew
    img[paint] = np.array([215, 222, 226]) + fine[paint, None] * 0.5
    # a few oil stains and patches on the asphalt
    for _ in range(40):
        cx, cy = rng.integers(0, n, 2)
        if not road[cy, cx]:
            continue
        cv2.ellipse(img, (int(cx), int(cy)), (int(rng.integers(5, 25)), int(rng.integers(4, 14))),
                    float(rng.uniform(0, 180)), 0, 360, (70, 72, 74), -1)
    return np.clip(img, 0, 255).astype(np.uint8), L, ppm


def buildings(rng):
    """Low blocks on the four corners (static 3D boxes)."""
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for _ in range(3):
                x0 = sx * rng.uniform(HALF + 10, HALF + 16)
                y0 = sy * rng.uniform(HALF + 12, HALF + 45)
                out.append((x0, y0, rng.uniform(7, 11), rng.uniform(7, 11), rng.uniform(3, 7),
                            rng.integers(120, 200, 3).tolist(), sx, sy))
    return out

# ---------------------------------------------------------------- vehicles


def vehicle_parts(cls, rng):
    """List of boxes (dx_from_centre_along_length, length, width, z0, z1, colour) for one vehicle."""
    paint = [(40, 40, 170), (200, 200, 205), (30, 30, 32), (150, 90, 30), (60, 120, 60), (225, 228, 230),
             (110, 110, 115), (40, 150, 210), (20, 60, 120)]
    if cls == "car":
        L, Wd = rng.uniform(4.0, 4.8), rng.uniform(1.7, 1.85)
        c = paint[rng.integers(len(paint))]
        return L, Wd, [(0, L, Wd, 0.25, 0.95, c), (-0.2, L * 0.5, Wd * 0.88, 0.95, 1.45, c)]
    if cls == "motorcycle":
        c = paint[rng.integers(len(paint))]
        return 2.0, 0.75, [(0, 2.0, 0.6, 0.3, 0.9, c), (-0.2, 0.55, 0.55, 0.9, 1.7, (40, 50, 60))]
    if cls == "bus":
        L = rng.uniform(10.5, 12.0)
        c = [(30, 200, 240), (230, 230, 230), (160, 90, 30)][rng.integers(3)]
        return L, 2.5, [(0, L, 2.5, 0.35, 3.1, c)]
    L = rng.uniform(7.0, 9.0)                                                   # truck: cab + cargo box
    c_cab = paint[rng.integers(len(paint))]
    c_box = [(210, 210, 210), (40, 40, 160), (60, 100, 60), (180, 180, 190)][rng.integers(4)]
    return L, 2.45, [(L / 2 - 1.1, 2.1, 2.35, 0.45, 2.6, c_cab), (-1.2, L - 2.4, 2.45, 0.55, 3.3, c_box)]


class Vehicle:
    def __init__(self, vid, cls, route, rng, frame):
        self.id, self.cls, self.route = vid, cls, route
        self.L, self.Wd, self.parts = vehicle_parts(cls, rng)
        self.s = 0.0
        self.vmax = {"car": 11, "motorcycle": 12, "bus": 8.5, "truck": 8.5}[cls] * rng.uniform(0.8, 1.1)
        self.v = self.vmax * 0.8
        self.born = frame
        self.blocked = 0
        self.crossed = None

    def pose(self):
        pts, s = self.route["pts"], self.route["s"]
        i = min(np.searchsorted(s, self.s), len(pts) - 2)
        j = min(i + 4, len(pts) - 1)
        i0 = max(i - 4, 0)
        d = pts[j] - pts[i0]
        return pts[i], d / (np.linalg.norm(d) + 1e-9)


def light_green(arm, t):
    """Four-phase signal: each arm gets 10 s of green in turn, then 2 s all-red."""
    cyc = t % 48.0
    return arm * 12.0 <= cyc < arm * 12.0 + 10.0


def box_corners(c, h, dx, L, Wd, z0, z1):
    n = np.array([-h[1], h[0]])
    centre = c + h * dx
    pts = []
    for z in (z0, z1):
        for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            p = centre + h * a * L / 2 + n * b * Wd / 2
            pts.append([p[0], p[1], z])
    return np.array(pts)


FACES = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def draw_box(img, P, colour, K, R, t, Ccam, light):
    uv, z = project(P, K, R, t)
    centre = P.mean(0)
    faces = []
    for f in FACES:
        q = P[list(f)]
        nrm = np.cross(q[1] - q[0], q[3] - q[0])
        nrm /= np.linalg.norm(nrm) + 1e-9
        if np.dot(nrm, q.mean(0) - centre) < 0:
            nrm = -nrm
        if np.dot(nrm, Ccam - q.mean(0)) <= 0:
            continue
        shade = 0.55 + 0.45 * max(0.0, float(np.dot(nrm, light)))
        faces.append((np.linalg.norm(q.mean(0) - Ccam), f, shade, nrm[2] > 0.9))
    for _, f, shade, top in sorted(faces, reverse=True):
        col = tuple(int(min(255, c * shade)) for c in colour)
        poly = np.round(uv[list(f)] * 8).astype(np.int32)
        cv2.fillConvexPoly(img, poly, col, cv2.LINE_AA, shift=3)
        cv2.polylines(img, [poly], True, tuple(int(c * shade * 0.6) for c in colour), 1, cv2.LINE_AA, shift=3)
    return uv


def shadow_poly(P, sun):
    """Project box corners along the sun direction onto the ground; return the convex hull (metres)."""
    g = P[:, :2] - P[:, 2:3] / sun[2] * sun[:2]
    return cv2.convexHull(g.astype(np.float32))[:, 0]

# ---------------------------------------------------------------- main loop


def simulate(out, seed, seconds, rate):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    K, R, t, Ccam = camera(rng)
    Hg = ground_homography(K, R, t)
    tex, L, ppm = ground_texture(rng)
    # texture pixel (u, v) -> metres (u/ppm - L, L - v/ppm) -> image
    A = np.array([[1 / ppm, 0, -L], [0, -1 / ppm, L], [0, 0, 1]])
    bg = cv2.warpPerspective(tex, Hg @ A, (W, H), flags=cv2.INTER_AREA, borderValue=(120, 150, 160))
    sun = np.array([-rng.uniform(0.5, 0.9), rng.uniform(-0.4, 0.2), -0.75])
    sun /= np.linalg.norm(sun)
    light = -sun
    blds = buildings(rng)
    static = bg.copy()
    shadow_mask = np.zeros((H, W), np.uint8)
    for x0, y0, bw, bl, bh, col, sx, sy in blds:
        P = box_corners(np.array([x0, y0]), np.array([1.0, 0]), 0, bw, bl, 0, bh)
        g = shadow_poly(P, sun)
        uv = cv2.perspectiveTransform(g[None].astype(np.float64), Hg)[0]
        cv2.fillPoly(shadow_mask, [np.round(uv).astype(np.int32)], 255)
    static = np.where(shadow_mask[..., None] > 0, (static * 0.6).astype(np.uint8), static)
    for b in sorted(blds, key=lambda b: -np.linalg.norm(np.array([b[0], b[1], 0]) - Ccam)):
        x0, y0, bw, bl, bh, col, sx, sy = b
        draw_box(static, box_corners(np.array([x0, y0]), np.array([1.0, 0]), 0, bw, bl, 0, bh), col, K, R, t, Ccam, light)
    rts = routes()
    lines = exit_lines()
    writer = cv2.VideoWriter(os.path.join(out, "junction.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    vehicles, done, vid = [], [], 0
    n_frames = int(seconds * FPS)
    rec_box, rec_cls, rec_id, rec_xy, rec_v, rec_frame = [], [], [], [], [], []
    cloud = np.cumsum(rng.normal(0, 0.004, n_frames))
    cloud = 1 + 0.12 * np.tanh(cloud / 0.15) + 0.04 * np.sin(np.arange(n_frames) / 400)
    noise_bank = [rng.normal(0, 3.2, (H, W, 3)).astype(np.int16) for _ in range(6)]
    dt = 1.0 / FPS
    entries = {}
    for i, r in enumerate(rts):
        entries.setdefault((r["arm"], r["lane"]), []).append(i)
    for fr in range(n_frames):
        tsec = fr * dt
        # spawn
        for (arm, lane), idx in entries.items():
            if rng.random() < rate * dt:
                ri = idx[rng.integers(len(idx))]
                r = rts[ri]
                if all(not (v.route["arm"] == arm and v.route["lane"] == lane and v.s < 14) for v in vehicles):
                    cls = CLASSES[rng.choice(4, p=MIX)]
                    if cls in ("bus", "truck") and r["turn"] == "left" and rng.random() < 0.5:
                        cls = "car"
                    vehicles.append(Vehicle(vid, cls, r, rng, fr))
                    vid += 1
        # move: lights + car following
        poses = [v.pose() for v in vehicles]
        for k, v in enumerate(vehicles):
            c, h = poses[k]
            target = v.vmax
            r = v.route
            front = v.s + v.L / 2
            gap_stop = r["stop_s"] - front
            if not light_green(r["arm"], tsec) and 0 < gap_stop < 30 and v.v ** 2 / (2 * 4.5) < gap_stop + 0.5:
                target = min(target, max(0.0, (gap_stop - 1.0) * 0.8))
            if r["turn"] != "straight" and r["stop_s"] - 2 < v.s < r["stop_s"] + 25:
                target = min(target, 6.0)
            for m, u in enumerate(vehicles):
                if m == k:
                    continue
                d = poses[m][0] - c
                along = float(np.dot(d, h))
                lat = abs(float(h[0] * d[1] - h[1] * d[0]))
                need = (v.L + u.L) / 2 + 1.8
                if 0 < along < need + 2.0 * v.v + 4 and lat < (v.Wd + u.Wd) / 2 + 0.3:
                    if v.blocked > 3 * FPS and abs(c[0]) < STOP and abs(c[1]) < STOP:
                        continue                                    # unlock a jam inside the box
                    target = min(target, max(0.0, (along - need) * 0.9))
            acc = np.clip((target - v.v) / 0.6, -6.0, 2.5)
            v.v = max(0.0, v.v + acc * dt)
            v.blocked = v.blocked + 1 if v.v < 0.3 else 0
            prev_c = c
            v.s += v.v * dt
            c2, h2 = v.pose()
            if v.crossed is None:
                for name, seg in lines.items():
                    if segments_cross(prev_c, c2, seg[0], seg[1]):
                        v.crossed = (name, fr)
            if v.s >= r["s"][-1] - 1:
                done.append(v)
        vehicles = [v for v in vehicles if v not in done]
        # render
        frame = static.copy()
        smask = np.zeros((H, W), np.uint8)
        bodies = []
        for v in vehicles:
            c, h = v.pose()
            if (R @ np.r_[c, 0.0] + t)[2] < 4:                 # behind / under the camera
                continue
            for dx, l, wd, z0, z1, col in v.parts:
                P = box_corners(c, h, dx, l, wd, 0 if z0 < 0.5 else z0, z1)
                g = shadow_poly(P, sun)
                uv = cv2.perspectiveTransform(g[None].astype(np.float64), Hg)[0]
                cv2.fillPoly(smask, [np.round(uv).astype(np.int32)], 255, cv2.LINE_AA)
            bodies.append((np.linalg.norm(np.r_[c, 0.8] - Ccam), v, c, h))
        shaded = cv2.convertScaleAbs(frame, alpha=0.58)
        np.copyto(frame, shaded, where=(smask > 0)[..., None])
        for _, v, c, h in sorted(bodies, key=lambda b: -b[0]):
            uvs = []
            for dx, l, wd, z0, z1, col in v.parts:
                P = box_corners(c, h, dx, l, wd, z0, z1)
                uvs.append(draw_box(frame, P, col, K, R, t, Ccam, light))
                if v.cls in ("car", "bus") and z1 - z0 > 0.4:
                    glass(frame, c, h, dx, l, wd, z1, v.cls, K, R, t)
            uv = np.vstack(uvs)
            x0, y0 = np.clip(uv.min(0), 0, [W - 1, H - 1])
            x1, y1 = np.clip(uv.max(0), 0, [W - 1, H - 1])
            if x1 - x0 > 2 and y1 - y0 > 2:
                rec_box.append([x0, y0, x1, y1]); rec_cls.append(CLASSES.index(v.cls)); rec_id.append(v.id)
                rec_xy.append(c); rec_v.append(v.v); rec_frame.append(fr)
        # camera effects
        frame = cv2.convertScaleAbs(frame, alpha=float(cloud[fr]))
        sway = rng.normal(0, 0.25, 2) + 0.4 * np.sin(np.array([fr / 37, fr / 53]))
        frame = cv2.warpAffine(frame, np.float32([[1, 0, sway[0]], [0, 1, sway[1]]]), (W, H),
                               borderMode=cv2.BORDER_REPLICATE)
        frame = np.clip(frame.astype(np.int16) + noise_bank[fr % 6], 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()
    gt = {"fps": FPS, "frames": n_frames, "classes": CLASSES,
          "vehicles": [dict(id=v.id, cls=v.cls, arm=int(v.route["arm"]), turn=v.route["turn"],
                            exit=(v.crossed[0] if v.crossed else None), frame=(v.crossed[1] if v.crossed else None))
                       for v in done + vehicles]}
    json.dump(gt, open(os.path.join(out, "ground_truth.json"), "w"), indent=0)
    np.savez_compressed(os.path.join(out, "boxes.npz"), box=np.array(rec_box, np.float32), cls=np.array(rec_cls),
                        id=np.array(rec_id), xy=np.array(rec_xy, np.float32), v=np.array(rec_v, np.float32),
                        frame=np.array(rec_frame))
    # calibration: 4 stop-line / lane corners as a surveyor would measure them
    ground_pts = np.array([[-HALF, -STOP], [HALF, -STOP], [HALF, STOP], [-HALF, STOP]], np.float64)
    img_pts = cv2.perspectiveTransform(ground_pts[None], Hg)[0]
    calib = {"image_points": np.round(img_pts, 1).tolist(), "ground_points_m": ground_pts.tolist(),
             "count_lines_m": {k: v.tolist() for k, v in lines.items()}}
    # region of interest: the carriageways up to 60 m out, as a mask image (on a real camera you draw this)
    yy, xx = np.mgrid[0:1200, 0:1200]
    X, Y = xx / 10 - 60, 60 - yy / 10
    road = (((np.abs(X) <= HALF + 0.8) | (np.abs(Y) <= HALF + 0.8))).astype(np.uint8) * 255
    A2 = np.array([[0.1, 0, -60], [0, -0.1, 60], [0, 0, 1]])
    cv2.imwrite(os.path.join(out, "roi.png"), cv2.warpPerspective(road, Hg @ A2, (W, H), flags=cv2.INTER_NEAREST))
    json.dump(calib, open(os.path.join(out, "calibration.json"), "w"), indent=1)
    exits = sum(v.crossed is not None for v in done + vehicles)
    print(f"{out}: {n_frames} frames, {vid} vehicles spawned, {exits} crossed a counting line")


def glass(img, c, h, dx, l, wd, z1, cls, K, R, t):
    """Dark windscreen / window band on the roof's front edge for cars and buses."""
    n = np.array([-h[1], h[0]])
    if cls == "car":
        f = c + h * (dx + l / 2 - 0.05)
        b = c + h * (dx + l / 2 - 0.55)
        q = np.array([[*(f + n * wd * 0.45), z1 - 0.35], [*(f - n * wd * 0.45), z1 - 0.35],
                      [*(b - n * wd * 0.45), z1 - 0.02], [*(b + n * wd * 0.45), z1 - 0.02]])
    else:
        f = c + h * (dx + l / 2 - 0.05)
        b = c + h * (dx + l / 2 - 0.9)
        q = np.array([[*(f + n * wd * 0.48), z1 - 0.01], [*(f - n * wd * 0.48), z1 - 0.01],
                      [*(b - n * wd * 0.48), z1 - 0.01], [*(b + n * wd * 0.48), z1 - 0.01]])
    uv, _ = project(q, K, R, t)
    cv2.fillConvexPoly(img, np.round(uv * 8).astype(np.int32), (55, 45, 40), cv2.LINE_AA, shift=3)


def segments_cross(p, q, a, b):
    def orient(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return (orient(a, b, p) * orient(a, b, q) < 0) and (orient(p, q, a) * orient(p, q, b) < 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/seed1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--rate", type=float, default=0.16, help="arrivals per second per entry lane")
    a = ap.parse_args()
    simulate(a.out, a.seed, a.seconds, a.rate)


if __name__ == "__main__":
    main()
