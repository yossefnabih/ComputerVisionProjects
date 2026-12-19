"""Classical, explainable lane detector.

Per frame:
  1. (optional) colour mask: keep white + yellow paint in HLS space
  2. grayscale -> Gaussian blur -> Canny
  3. trapezoidal region of interest (road ahead of the car)
  4. probabilistic Hough transform (HoughLinesP) -> line segments
  5. slope-based split: negative slope + left half = left lane, positive + right half = right
  6. length-weighted least-squares fit x = m*y + b for each side
Across frames (LaneTracker):
  7. sanity checks (plausible lane width, no sudden jumps) + exponential smoothing,
     and the last good lane is held for a few frames when paint is missing
  8. lateral offset from the lane centre -> lane-departure warning
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

LANE_WIDTH_M = 3.7  # standard highway lane width, used to convert px -> m


@dataclass
class Params:
    blur: int = 5
    canny_lo: int = 50
    canny_hi: int = 150
    # ROI trapezoid as fractions of (width, height): bottom-left, top-left, top-right, bottom-right
    roi: tuple = ((0.08, 0.93), (0.44, 0.62), (0.56, 0.62), (0.96, 0.93))
    hough_thresh: int = 20
    min_len_frac: float = 0.02      # min segment length, fraction of width
    max_gap_frac: float = 0.15      # max gap to join segments, fraction of width
    min_slope: float = 0.45         # |dy/dx|: rejects near-horizontal segments (shadows, cars)
    max_slope: float = 3.0
    color_mask: bool = True         # white/yellow paint mask before Canny
    alpha: float = 0.25             # smoothing weight of the new measurement
    hold_frames: int = 8            # keep the last lane this long when it disappears
    max_jump_frac: float = 0.08     # reject a new lane whose bottom x jumps more than this (x width)


def color_mask(img, roi_mask=None):
    """White and yellow paint in HLS, with thresholds ADAPTED to the frame's road brightness
    (median and 99.5th percentile of lightness inside the ROI), so it also works at night."""
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    L = hls[:, :, 1]
    vals = L[roi_mask > 0] if roi_mask is not None else L.ravel()
    med, top = np.median(vals), np.percentile(vals, 99.5)
    thr = int(min(190, med + 0.5 * (top - med)))          # day ~165-190, night ~50-60
    white = cv2.inRange(hls, (0, max(thr, int(med) + 15), 0), (180, 255, 255))
    yellow = cv2.inRange(hls, (12, int(0.6 * thr), 90), (38, 255, 255))
    return cv2.bitwise_or(white, yellow)


def roi_polygon(shape, p):
    h, w = shape[:2]
    return np.int32([[(x * w, y * h) for x, y in p.roi]])


def edges(img, p):
    roi = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(roi, roi_polygon(img.shape, p), 255)
    if p.color_mask:
        # edges of the paint mask itself: independent of absolute brightness
        src = color_mask(img, roi)
    else:
        src = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    src = cv2.GaussianBlur(src, (p.blur, p.blur), 0)
    e = cv2.Canny(src, p.canny_lo, p.canny_hi)
    return cv2.bitwise_and(e, roi)


def segments(e, p):
    w = e.shape[1]
    s = cv2.HoughLinesP(e, 1, np.pi / 180, p.hough_thresh,
                        minLineLength=p.min_len_frac * w, maxLineGap=p.max_gap_frac * w)
    return np.zeros((0, 4)) if s is None else s.reshape(-1, 4).astype(float)   # OpenCV 4 and 5 shapes


def split_and_fit(segs, shape, p):
    """Returns {'left': (m, b) or None, 'right': ...} with x = m*y + b, plus the kept segments."""
    h, w = shape[:2]
    out, kept = {}, {"left": [], "right": []}
    for side in ("left", "right"):
        ys, xs, wts = [], [], []
        for x1, y1, x2, y2 in segs:
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if not p.min_slope <= abs(slope) <= p.max_slope:
                continue
            mid = (x1 + x2) / 2
            # image y grows downwards: the LEFT lane line rises to the right -> negative slope
            if side == "left" and (slope > 0 or mid > 0.55 * w):
                continue
            if side == "right" and (slope < 0 or mid < 0.45 * w):
                continue
            length = np.hypot(x2 - x1, y2 - y1)
            ys += [y1, y2]
            xs += [x1, x2]
            wts += [length, length]
            kept[side].append((x1, y1, x2, y2))
        if len(xs) >= 2 and np.ptp(ys) > 0.03 * h:
            m, b = np.polyfit(ys, xs, 1, w=np.sqrt(wts))    # x as a function of y: no vertical-line issue
            out[side] = (m, b)
        else:
            out[side] = None
    return out, kept


@dataclass
class LaneTracker:
    p: Params
    shape: tuple
    state: dict = field(default_factory=lambda: {"left": None, "right": None})
    missed: dict = field(default_factory=lambda: {"left": 0, "right": 0})

    def x_at(self, line, y):
        return line[0] * y + line[1]

    def update(self, fits):
        h, w = self.shape[:2]
        yb = self.p.roi[0][1] * h
        for side, new in fits.items():
            old = self.state[side]
            if new is not None and old is not None:
                if abs(self.x_at(new, yb) - self.x_at(old, yb)) > self.p.max_jump_frac * w:
                    new = None                       # implausible jump: treat as a miss
            if new is None:
                self.missed[side] += 1
                if self.missed[side] > self.p.hold_frames:
                    self.state[side] = None
                continue
            self.missed[side] = 0
            a = self.p.alpha
            self.state[side] = new if old is None else tuple(a * n + (1 - a) * o for n, o in zip(new, old))
        # lane-width sanity check at the bottom of the ROI
        L, R = self.state["left"], self.state["right"]
        if L is not None and R is not None:
            width = self.x_at(R, yb) - self.x_at(L, yb)
            if not 0.25 * w < width < 1.2 * w:
                self.state = {"left": None, "right": None}
        return self.state

    def offset(self):
        """Signed offset (m) of the camera from the lane centre: + means drifting right."""
        L, R = self.state["left"], self.state["right"]
        if L is None or R is None:
            return None
        h, w = self.shape[:2]
        yb = self.p.roi[0][1] * h
        xl, xr = self.x_at(L, yb), self.x_at(R, yb)
        return (w / 2 - (xl + xr) / 2) * LANE_WIDTH_M / (xr - xl)


def draw(img, state, p, offset=None, warn_m=0.5, segs=None):
    h, w = img.shape[:2]
    yb, yt = p.roi[0][1] * h, p.roi[1][1] * h
    overlay = img.copy()
    pts = {}
    for side, line in state.items():
        if line is None:
            continue
        m, b = line
        pts[side] = [(int(m * yb + b), int(yb)), (int(m * yt + b), int(yt))]
    if len(pts) == 2:
        poly = np.int32([pts["left"][0], pts["left"][1], pts["right"][1], pts["right"][0]])
        cv2.fillPoly(overlay, [poly], (0, 180, 0) if offset is None or abs(offset) < warn_m else (0, 0, 220))
    out = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)
    if segs:
        for side, col in (("left", (255, 120, 0)), ("right", (0, 200, 255))):
            for x1, y1, x2, y2 in segs.get(side, []):
                cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), col, 2, cv2.LINE_AA)
    for side, (a, b) in pts.items():
        cv2.line(out, a, b, (0, 0, 255), max(4, w // 160), cv2.LINE_AA)
    # HUD
    s = w / 960
    cv2.rectangle(out, (0, 0), (int(330 * s), int(70 * s)), (30, 30, 30), -1)
    if offset is None:
        txt, col = "Lane: searching...", (200, 200, 200)
    else:
        side = "right" if offset > 0 else "left"
        txt = f"Offset: {abs(offset):.2f} m {side}"
        col = (80, 255, 80) if abs(offset) < warn_m else (60, 60, 255)
    cv2.putText(out, txt, (int(12 * s), int(30 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, col, 2, cv2.LINE_AA)
    if offset is not None and abs(offset) >= warn_m:
        cv2.putText(out, "LANE DEPARTURE!", (int(12 * s), int(60 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75 * s, (60, 60, 255), 2, cv2.LINE_AA)
    return out


def process_frame(img, tracker, p, debug=False):
    e = edges(img, p)
    segs = segments(e, p)
    fits, kept = split_and_fit(segs, img.shape, p)
    state = tracker.update(fits)
    return state, fits, (kept if debug else None), e
