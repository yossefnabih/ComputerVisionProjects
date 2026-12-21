"""AR core: marker pose -> smoothing -> 3-D overlay.

pose:     ArucoDetector finds the visible markers of the 2 x 2 board. ALL their corners go into one
          solvePnP (IPPE for planar points, then Levenberg-Marquardt refinement) with the Lab 8
          calibration. Any single visible marker is enough, so a hand covering part of the sign
          does not lose the overlay.
          (Baseline for comparison: one marker only, SOLVEPNP_IPPE_SQUARE, which suffers from the
          well-known planar pose ambiguity: two poses explain a small square almost equally well.)
smoothing One-Euro filter (Casiez et al., CHI 2012) on translation and rotation: strong smoothing
          when the phone is still (no jitter), little when it moves fast (no lag).
hold      if the markers disappear for a moment, keep the last pose for up to 10 frames. A pose
          from a SINGLE visible marker that rotates > 5 deg away from the last one is distrusted
          too (a small, blurred, half-covered marker gives poor poses; the planar ambiguity
          is also resolved by taking the IPPE solution closest to the previous pose).
overlay   a 3-D information panel standing 60 mm out of the wall + an extruded arrow, projected
          with the estimated pose (cv2.projectPoints) and drawn with correct occlusion order.
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_JUMP_DEG = 5.0          # a 1-marker pose that rotates more than this from the last pose is not trusted


def load_board(path=os.path.join(HERE, "poster", "poster.json")):
    b = json.load(open(path))
    return {int(k): np.float64(v) for k, v in b["markers"].items()}


class Detector:
    def __init__(self):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)

    def __call__(self, img):
        corners, ids, _ = self.det.detectMarkers(img)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(np.float64) for c, i in zip(corners, ids.ravel())}


def pose_board(found, board, K, dist, prev=None):
    """All visible board corners -> one pose. With a single visible marker, IPPE returns TWO
    plausible poses (planar ambiguity); keep the one closest to the previous frame's pose."""
    ids = [i for i in found if i in board]
    if not ids:
        return None
    obj = np.concatenate([board[i] for i in ids])
    img = np.concatenate([found[i] for i in ids])
    n, rvs, tvs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not n:
        return None
    k = 0
    if prev is not None and len(rvs) > 1:
        k = int(np.argmin([rot_dist(rv.ravel(), prev[0]) for rv in rvs]))
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, rvs[k], tvs[k])
    return rv.ravel(), tv.ravel(), len(ids)


def rot_dist(r1, r2):
    R = cv2.Rodrigues(np.asarray(r1, float))[0].T @ cv2.Rodrigues(np.asarray(r2, float))[0]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pose_single(found, board, K, dist, mid=10):
    """Baseline: one 60 mm marker only (IPPE_SQUARE wants the corners centred on the marker)."""
    if mid not in found:
        return None
    obj = board[mid] - board[mid].mean(0)
    ok, rv, tv = cv2.solvePnP(obj, found[mid], K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    R = cv2.Rodrigues(rv)[0]
    tv = tv.ravel() - R @ board[mid].mean(0)          # back to the board origin
    return rv.ravel(), tv, 1


# --------------------------------------------------------------------------- One-Euro filter
class OneEuro:
    """Adaptive low-pass: cutoff = min_cutoff + beta * |speed|."""
    def __init__(self, fps, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.fps, self.mc, self.beta, self.dc = fps, min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    @staticmethod
    def _alpha(cut, fps):
        tau = 1 / (2 * np.pi * cut)
        return 1 / (1 + tau * fps)

    def __call__(self, x):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx = x, np.zeros_like(x)
            return x
        dx = (x - self.x) * self.fps
        a_d = self._alpha(self.dc, self.fps)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cut = self.mc + self.beta * np.linalg.norm(self.dx)
        a = self._alpha(cut, self.fps)
        self.x = a * x + (1 - a) * self.x
        return self.x


class PoseSmoother:
    """One-Euro on translation (mm) and on rotation (as a quaternion, kept in one hemisphere)."""
    def __init__(self, fps, min_cutoff=3.0, beta=0.05):
        self.ft = OneEuro(fps, min_cutoff, beta)
        self.fq = OneEuro(fps, min_cutoff, beta * 50)  # rotation 'speed' is much smaller than mm/s
        self.q_prev = None

    def __call__(self, rv, tv):
        q = rvec_to_quat(rv)
        if self.q_prev is not None and np.dot(q, self.q_prev) < 0:
            q = -q
        qs = self.fq(q)
        qs = qs / np.linalg.norm(qs)
        self.q_prev = qs
        return quat_to_rvec(qs), self.ft(tv)


def rvec_to_quat(rv):
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.array([1.0, 0, 0, 0])
    ax = rv / th
    return np.r_[np.cos(th / 2), np.sin(th / 2) * ax]


def quat_to_rvec(q):
    q = q / np.linalg.norm(q)
    th = 2 * np.arccos(np.clip(q[0], -1, 1))
    s = np.sqrt(max(1 - q[0] ** 2, 1e-12))
    return q[1:] / s * th


class Tracker:
    """Detector + board pose + smoothing + short hold when the markers are lost."""
    def __init__(self, K, dist, fps=30, smooth=True, single=False, hold=10, disambiguate=True,
                 min_cutoff=3.0, beta=0.05):
        self.K, self.dist = K, dist
        self.disambiguate, self.raw_last = disambiguate, None
        self.board = load_board()
        self.detect = Detector()
        self.smoother = PoseSmoother(fps, min_cutoff, beta) if smooth else None
        self.single, self.hold = single, hold
        self.last, self.lost = None, 0

    def update(self, img):
        found = self.detect(img)
        if self.single:
            p = pose_single(found, self.board, self.K, self.dist)
        else:
            p = pose_board(found, self.board, self.K, self.dist, self.raw_last if self.disambiguate else None)
        if p is None:
            self.lost += 1
            if self.last is not None and self.lost <= self.hold:
                return dict(rvec=self.last[0], tvec=self.last[1], n_markers=0, held=True, found=found)
            return None
        rv, tv, n = p
        if (n == 1 and self.raw_last is not None and self.disambiguate
                and rot_dist(rv, self.raw_last[0]) > MAX_JUMP_DEG):
            # one small, possibly blurred / half-covered marker and a sudden rotation: distrust it
            self.lost += 1
            if self.last is not None and self.lost <= self.hold:
                return dict(rvec=self.last[0], tvec=self.last[1], n_markers=0, held=True, found=found)
            return None
        self.lost = 0
        self.raw_last = (rv, tv)
        if self.smoother:
            rv, tv = self.smoother(rv, tv)
        self.last = (rv, tv)
        return dict(rvec=rv, tvec=tv, n_markers=n, held=False, found=found)


# --------------------------------------------------------------------------- overlay
PANEL = np.float64([[-95, 175, 60], [95, 175, 60], [95, 95, 60], [-95, 95, 60]])   # mm, 60 mm off the wall
ARROW_2D = np.float64([[0, 0], [70, 0], [70, -18], [115, 18], [70, 54], [70, 36], [0, 36]])  # pointing right


def panel_texture(lines=("Engineering Building B", "CSE labs - 2nd floor", "Lab 2.14 ->  30 m")):
    tex = np.full((320, 760, 3), (110, 52, 18), np.uint8)
    cv2.rectangle(tex, (8, 8), (751, 311), (255, 255, 255), 4)
    for k, t in enumerate(lines):
        cv2.putText(tex, t, (34, 100 + k * 85), cv2.FONT_HERSHEY_SIMPLEX, 1.55 if k == 0 else 1.3,
                    (255, 255, 255), 4 if k == 0 else 3, cv2.LINE_AA)
    return tex


def arrow_mesh(z0=10.0, z1=40.0, x0=-60.0, y0=-150.0):
    """Extruded arrow (prism) below the board, pointing right; returns faces as 3-D polygons."""
    top = np.c_[ARROW_2D + [x0, y0], np.full(len(ARROW_2D), z1)]
    bot = np.c_[ARROW_2D + [x0, y0], np.full(len(ARROW_2D), z0)]
    faces = [(top, (40, 200, 255))]
    for i in range(len(ARROW_2D)):
        j = (i + 1) % len(ARROW_2D)
        faces.append((np.array([top[i], top[j], bot[j], bot[i]]), (20, 140, 200)))
    return faces


def draw_overlay(img, rvec, tvec, K, dist, tex=None, axes=True):
    out = img.copy()
    R = cv2.Rodrigues(np.asarray(rvec, float))[0]
    t = np.asarray(tvec, float)
    cam_pos = -R.T @ t
    proj = lambda X: cv2.projectPoints(np.float64(X).reshape(-1, 1, 3), rvec, tvec, K, dist)[0].reshape(-1, 2)
    # arrow faces sorted far -> near (painter's algorithm), back faces skipped
    faces = []
    for poly, col in arrow_mesh():
        c = poly.mean(0)
        n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        if np.dot(n, cam_pos - c) <= 0 and len(poly) == 4:
            continue
        faces.append((np.linalg.norm(cam_pos - c), poly, col))
    for _, poly, col in sorted(faces, key=lambda f: -f[0]):
        p = proj(poly)
        if len(poly) > 4:                                  # the top face is concave: split it
            for tri in ((0, 1, 6), (1, 5, 6), (2, 3, 4)):
                cv2.fillConvexPoly(out, np.int32(p[list(tri)]), col, cv2.LINE_AA)
            cv2.fillConvexPoly(out, np.int32(p[[1, 2, 4, 5]]), col, cv2.LINE_AA)
        else:
            cv2.fillConvexPoly(out, np.int32(p), col, cv2.LINE_AA)
        cv2.polylines(out, [np.int32(p)], True, (10, 60, 90), 1, cv2.LINE_AA)
    # panel: posts + textured quad
    for X in PANEL[[2, 3]]:
        a, b = proj([X, [X[0], X[1], 0]])
        cv2.line(out, tuple(np.int32(a)), tuple(np.int32(b)), (60, 60, 60), 3, cv2.LINE_AA)
    tex = panel_texture() if tex is None else tex
    dst = proj(PANEL).astype(np.float32)
    h, w = tex.shape[:2]
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    warped = cv2.warpPerspective(tex, Hm, (out.shape[1], out.shape[0]))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Hm, (out.shape[1], out.shape[0]))
    out[mask > 127] = warped[mask > 127]
    if axes:
        cv2.drawFrameAxes(out, K, dist, np.asarray(rvec, float), np.asarray(tvec, float), 40, 2)
    return out
