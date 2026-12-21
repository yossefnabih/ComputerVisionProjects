"""Junction vehicle counter: detect -> track -> count line crossings -> classify -> speed.

Detection   MOG2 background subtraction; MOG2's shadow label (127) is dropped, then opening /
            closing, inside the road mask only.
Tracking    constant-velocity prediction + Hungarian assignment on centre distance (gated by box size).
Counting    every track's ground point (bottom-centre of its box, mapped to metres with the homography
            from 4 surveyed road-marking corners) is tested against the counting lines on the exit lanes,
            once per track and only when moving away from the junction centre.
Classes     each track collects up to 12 crops; the classifier's log-probabilities are summed over them.
Speed       ground-point displacement in metres over the last second (stretch goal of the brief).
"""
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

CLASSES = ["car", "motorcycle", "bus", "truck"]


class Calibration:
    def __init__(self, path):
        c = json.load(open(path))
        self.H_img2m, _ = cv2.findHomography(np.array(c["image_points"], np.float64),
                                             np.array(c["ground_points_m"], np.float64))
        self.H_m2img = np.linalg.inv(self.H_img2m)
        self.lines = {k: np.array(v, np.float64) for k, v in c["count_lines_m"].items()}

    def to_ground(self, pts):
        return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), self.H_img2m).reshape(-1, 2)

    def to_image(self, pts):
        return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), self.H_m2img).reshape(-1, 2)

    def px_per_m(self, uv):
        """Local scale of the ground plane at image point uv (pixels per metre)."""
        g = self.to_ground([uv])[0]
        a, b = self.to_image([g, g + [1.0, 0]]), self.to_image([g, g + [0, 1.0]])
        return float(np.sqrt(np.linalg.norm(a[1] - a[0]) * np.linalg.norm(b[1] - b[0])))


class Detector:
    def __init__(self, roi, history=3000, var_threshold=24, remove_shadows=True, morphology=True, min_area=60):
        self.bg = cv2.createBackgroundSubtractorMOG2(history, var_threshold, detectShadows=True)
        self.roi = roi
        self.remove_shadows, self.morphology, self.min_area = remove_shadows, morphology, min_area
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def __call__(self, frame):
        fg = self.bg.apply(frame)
        m = np.where(fg == 255, 255, 0).astype(np.uint8) if self.remove_shadows else np.where(fg > 0, 255, 0).astype(np.uint8)
        m = cv2.bitwise_and(m, self.roi)
        if self.morphology:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k_open)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_close)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            if cv2.contourArea(c) >= self.min_area:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append([x, y, x + w, y + h])
        return np.array(boxes, np.float32).reshape(-1, 4), m


class Track:
    _next = 0

    def __init__(self, box, frame_no):
        self.id = Track._next
        Track._next += 1
        self.box = box.copy()
        self.vel = np.zeros(2)
        self.hits, self.missed = 1, 0
        self.ground = []                 # (frame, x_m, y_m)
        self.boxes = []                  # (frame, box)
        self.logp = np.zeros(len(CLASSES))
        self.n_crops = 0
        self.counted = {}
        self.first = frame_no

    @property
    def centre(self):
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])

    def label(self):
        return CLASSES[int(np.argmax(self.logp))] if self.n_crops else "vehicle"

    def speed_kmh(self, fps, window=1.0):
        g = [p for p in self.ground if p[0] >= self.ground[-1][0] - window * fps] if self.ground else []
        if len(g) < 5:
            return None
        g = np.array(g)
        dt = (g[-1, 0] - g[0, 0]) / fps
        return float(np.linalg.norm(g[-1, 1:] - g[0, 1:]) / dt * 3.6) if dt > 0 else None


def iou(a, b):
    x0, y0 = np.maximum(a[:2], b[:2])
    x1, y1 = np.minimum(a[2:], b[2:])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def segments_cross(p, q, a, b, pad=0.3):
    """Does p->q cross segment a-b (extended by pad metres at both ends)?"""
    d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
    a, b = a - d * pad, b + d * pad

    def orient(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return (orient(a, b, p) * orient(a, b, q) < 0) and (orient(p, q, a) * orient(p, q, b) < 0)


class Counter:
    def __init__(self, calib, roi, classifier=None, fps=25, max_missed=10, min_hits=4, **det_kw):
        self.cal, self.fps = calib, fps
        self.det = Detector(roi, **det_kw)
        self.classifier = classifier
        self.tracks, self.events = [], []
        self.max_missed, self.min_hits = max_missed, min_hits
        self.frame_no = -1

    def step(self, frame):
        self.frame_no += 1
        f = self.frame_no
        boxes, mask = self.det(frame)
        # predict
        for t in self.tracks:
            t.box[[0, 2]] += t.vel[0]
            t.box[[1, 3]] += t.vel[1]
        # associate (centre distance, gated by the track's size)
        matched_t, matched_d = set(), set()
        if self.tracks and len(boxes):
            tc = np.array([t.centre for t in self.tracks])
            dc = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
            size = np.array([max(t.box[2] - t.box[0], t.box[3] - t.box[1]) for t in self.tracks])
            cost = np.linalg.norm(tc[:, None] - dc[None], axis=2) / (0.6 * size[:, None] + 10)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1.0:
                    t = self.tracks[i]
                    new_c = dc[j]
                    old_c = t.centre - t.vel
                    t.vel = 0.6 * t.vel + 0.4 * (new_c - old_c)
                    t.box = boxes[j].copy()
                    t.hits += 1
                    t.missed = 0
                    matched_t.add(i)
                    matched_d.add(j)
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.missed += 1
        for j in range(len(boxes)):
            if j not in matched_d:
                self.tracks.append(Track(boxes[j], f))
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        # ground point, counting, classification
        want = []
        for t in self.tracks:
            if t.missed:
                continue
            if t.box[3] >= self.det.roi.shape[0] - 2 or t.box[0] <= 1 or t.box[2] >= self.det.roi.shape[1] - 2:
                continue                                  # cut by the frame edge: its bottom is not the vehicle's
            bottom = [(t.box[0] + t.box[2]) / 2, t.box[3]]
            g = self.cal.to_ground([bottom])[0]
            prev = t.ground[-1][1:] if t.ground else None
            t.ground.append((f, g[0], g[1]))
            t.boxes.append((f, t.box.copy()))
            if self.classifier is not None and t.n_crops < 12 and t.hits % 3 == 0:
                crop = crop_box(frame, t.box)
                if crop is not None:
                    want.append((t, crop, geometry(self.cal, t.box)))
            if prev is not None and t.hits >= self.min_hits:
                for name, seg in self.cal.lines.items():
                    outward = np.linalg.norm(g) > np.linalg.norm(prev)      # leaving the junction, not queuing in
                    if not t.counted and outward and segments_cross(np.array(prev), g, seg[0], seg[1]):
                        t.counted[name] = f
                        self.events.append(dict(track=t.id, line=name, frame=f, track_ref=t,
                                                speed_kmh=t.speed_kmh(self.fps)))
        if want:                                                   # one classifier call per frame
            P = self.classifier(np.stack([w[1] for w in want]), np.array([w[2] for w in want], np.float32))
            for (t, _, _), p in zip(want, P):
                t.logp += np.log(p + 1e-6)
                t.n_crops += 1
        return boxes, mask

    def finish(self):
        """Final class per counted track (more crops may have arrived after the crossing)."""
        return [dict(track=e["track"], line=e["line"], frame=e["frame"], cls=e["track_ref"].label(),
                     speed_kmh=e["speed_kmh"] if e["speed_kmh"] is not None else e["track_ref"].speed_kmh(self.fps))
                for e in self.events]


def geometry(cal, box):
    """Size of a box in metres at its ground position: area, width, height, and pixel aspect ratio."""
    ppm = cal.px_per_m([(box[0] + box[2]) / 2, box[3]])
    w, h = (box[2] - box[0]) / ppm, (box[3] - box[1]) / ppm
    return [w * h, w, h, (box[2] - box[0]) / max(1.0, box[3] - box[1])]


def crop_box(frame, box, pad=0.12, size=64):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 6 or h < 6:
        return None
    s = max(w, h) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    M = np.float32([[size / s, 0, size / 2 - cx * size / s], [0, size / s, size / 2 - cy * size / s]])
    return cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def draw(frame, counter, totals):
    out = frame.copy()
    for name, seg in counter.cal.lines.items():
        p = counter.cal.to_image(seg).astype(int)
        cv2.line(out, tuple(p[0]), tuple(p[1]), (60, 200, 255), 2, cv2.LINE_AA)
    colours = {"car": (230, 160, 60), "motorcycle": (80, 200, 80), "bus": (40, 170, 240), "truck": (200, 80, 200),
               "vehicle": (200, 200, 200)}
    for t in counter.tracks:
        if t.missed or t.hits < counter.min_hits:
            continue
        x0, y0, x1, y1 = t.box.astype(int)
        col = colours[t.label()]
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2 if t.counted else 1, cv2.LINE_AA)
        sp = t.speed_kmh(counter.fps)
        txt = t.label() + (f" {sp:.0f} km/h" if sp is not None else "")
        cv2.putText(out, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    # tally panel
    cv2.rectangle(out, (8, 8), (190, 30 + 18 * len(CLASSES)), (25, 25, 25), -1)
    cv2.putText(out, f"counted: {sum(totals.values())}", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for k, c in enumerate(CLASSES):
        cv2.putText(out, f"{c:<11}{totals.get(c, 0):>4}", (16, 46 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    colours[c], 1, cv2.LINE_AA)
    return out
