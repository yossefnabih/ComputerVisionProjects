"""Parking-bay occupancy from a fixed camera.

Why not MOG2 alone? Background subtraction only sees CHANGE: a car that stays parked is slowly
absorbed into the background model and is then reported as a free bay. So this detector uses:

  appearance  E = mean |gradient of log(brightness)| inside the bay (lines excluded).
              A car has windows, outline and roof edges; empty asphalt is smooth. The log makes
              the feature ignore lighting changes (day -> evening, cloud shadows): a brightness
              factor becomes an additive constant, which the gradient removes.
  threshold   chosen automatically with Otsu on E over the first frames (empty and occupied bays
              form two clusters), so no labelled data is needed. Hysteresis around it.
  persistence a new state must hold for K frames (pedestrians, a passing car's edge)
  motion gate (optional, off by default) MOG2: a bay may only change state if something MOVED in
              it recently. On the test clips it made no measurable difference, because the log-gradient
              feature already ignores clouds and the evening fade; it is kept as a safety option.
"""
import json

import cv2
import numpy as np


class Params:
    scale = 0.5            # processing resolution (640 x 360 for a 1280 x 720 camera)
    inset = 7              # px (processing scale) trimmed inside each bay: painted lines excluded
    blur = 1.5             # Gaussian sigma before the gradient (sensor noise)
    margin = 0.12          # hysteresis: on above T*(1+margin), off below T*(1-margin)
    persist = 3            # frames a new state must hold (0.3 s at 10 fps)
    motion_window = 80     # frames: motion must have happened this recently to allow a change
    motion_min = 0.08      # share of the bay that MOG2 marks as moving
    calib_frames = 50      # frames used to pick the Otsu threshold


def load_bays(path):
    d = json.load(open(path))
    return d["bays"], d.get("size")


def bay_masks(bays, shape, p):
    masks = []
    for poly in bays:
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.int32(np.array(poly) * p.scale)], 255)
        m = cv2.erode(m, np.ones((2 * p.inset + 1, 2 * p.inset + 1), np.uint8))
        masks.append(m > 0)
    return masks


def edge_energy(gray, masks, p):
    """E per bay: mean gradient magnitude of log brightness."""
    lg = np.log1p(cv2.GaussianBlur(gray.astype(np.float32), (0, 0), p.blur))
    g = cv2.magnitude(cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=3))
    return np.array([g[m].mean() for m in masks])


def otsu_1d(values):
    """Otsu threshold on a 1-D sample (between-class variance maximised)."""
    v = np.sort(np.asarray(values, float))
    best, thr = -1, v.mean()
    for i in range(1, len(v)):
        w0, w1 = i / len(v), 1 - i / len(v)
        between = w0 * w1 * (v[:i].mean() - v[i:].mean()) ** 2
        if between > best:
            best, thr = between, (v[i - 1] + v[i]) / 2
    return thr


class OccupancyDetector:
    def __init__(self, bays, frame_shape, p=None, use_motion=False, use_hysteresis=True):
        self.p = p or Params()
        h, w = frame_shape[:2]
        self.size = (round(w * self.p.scale), round(h * self.p.scale))
        self.masks = bay_masks(bays, self.size[::-1], self.p)
        self.mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
        self.use_motion, self.use_hysteresis = use_motion, use_hysteresis
        self.n = len(bays)
        self.calib = []
        self.T = None
        self.state = np.zeros(self.n, bool)
        self.pending = np.zeros(self.n, int)        # frames the opposite state has held
        self.last_motion = np.full(self.n, -10 ** 9)
        self.t = 0

    def update(self, frame):
        p = self.p
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        E = edge_energy(gray, self.masks, p)
        fg = self.mog.apply(small)
        moving = np.array([(fg[m] == 255).mean() for m in self.masks])   # 127 = shadow, ignored
        self.last_motion[moving > p.motion_min] = self.t
        if self.T is None:                                     # automatic threshold
            self.calib.append(E)
            if len(self.calib) >= p.calib_frames:
                self.T = otsu_1d(np.concatenate(self.calib))
                self.state = np.median(self.calib, axis=0) > self.T
        else:
            hi, lo = (self.T * (1 + p.margin), self.T * (1 - p.margin)) if self.use_hysteresis else (self.T, self.T)
            want_on, want_off = E > hi, E < lo
            flip = (~self.state & want_on) | (self.state & want_off)
            self.pending = np.where(flip, self.pending + 1, 0)
            k = p.persist if self.use_hysteresis else 1
            ready = self.pending >= k
            if self.use_motion:
                ready &= (self.t - self.last_motion) <= p.motion_window
            self.state[ready] = ~self.state[ready]
            self.pending[ready] = 0
        self.t += 1
        return self.state.copy(), E, moving


class Mog2OnlyDetector:
    """Baseline: a bay is occupied when MOG2 marks enough of it as foreground."""
    def __init__(self, bays, frame_shape, p=None, thresh=0.3):
        self.p = p or Params()
        h, w = frame_shape[:2]
        self.size = (round(w * self.p.scale), round(h * self.p.scale))
        self.masks = bay_masks(bays, self.size[::-1], self.p)
        self.mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
        self.thresh = thresh

    def update(self, frame):
        fg = self.mog.apply(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA))
        r = np.array([(fg[m] == 255).mean() for m in self.masks])
        return r > self.thresh, None, r


def draw(frame, bays, state, t=None, fps=10):
    out = frame.copy()
    over = frame.copy()
    for poly, occ in zip(bays, state):
        col = (40, 40, 230) if occ else (60, 200, 60)
        cv2.fillPoly(over, [np.int32(poly)], col)
    out = cv2.addWeighted(over, 0.35, out, 0.65, 0)
    for poly, occ in zip(bays, state):
        cv2.polylines(out, [np.int32(poly)], True, (40, 40, 230) if occ else (60, 200, 60), 2, cv2.LINE_AA)
    free = int((~np.asarray(state)).sum())
    cv2.rectangle(out, (0, 0), (380, 44), (20, 20, 20), -1)
    txt = f"FREE {free}/{len(state)}" + (f"   t={t / fps:5.1f}s" if t is not None else "")
    cv2.putText(out, txt, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out
