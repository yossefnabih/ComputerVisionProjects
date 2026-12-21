"""Measure fruit in millimetres from one photo of fruit on the ArUco mat.

Pipeline
  1. undistort-aware pose: ArUco corners (any subset of the 4 markers) -> solvePnP with the Lab 8
     calibration (K + lens distortion) -> camera pose relative to the mat (z = 0, mm)
  2. segmentation: inside the mat, fruit = saturated or dark pixels that are not a marker,
     then GrabCut refines every blob (seeded from that mask)
  3. silhouette -> 3-D size. Every outline pixel defines a viewing ray that GRAZES the fruit.
     The fruit is modelled as a spheroid lying on the table (centre height = its half-width b,
     long axis horizontal at angle theta). least_squares finds (x, y, theta, a, b) so that every
     outline ray is tangent to it. A sphere (a = b) is fitted too; the spheroid is kept only
     when it is clearly elongated.
  Baseline (Lab 8's flat method): back-project the outline onto the table and take the size of
  that footprint. That is exact for a coin, but it OVERESTIMATES a 3-D fruit, because the top of
  the fruit projects far behind it.
"""
import json
import os

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_OUTLINE = 0.6                     # share of the outline that must be true silhouette to measure
MAX_RMS = 1.0                         # mm: a fit that misses the outline rays by more is 'uncertain'
DENSITY = {"default": 0.95}           # g/cm^3, typical for fresh fruit (orange ~0.9-1.0, apple ~0.8)


def load_calibration(path=os.path.join(HERE, "calibration.json")):
    c = json.load(open(path))
    return np.array(c["K"]), np.array(c["dist"]), tuple(c["image_size"])


def load_mat(path=os.path.join(HERE, "mat", "mat.json")):
    return json.load(open(path))


# ------------------------------------------------------------------------ 1. pose
def mat_pose(img, K, dist, mat):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(img)
    if ids is None:
        return None
    obj, imgp, used = [], [], []
    for c, i in zip(corners, ids.ravel()):
        if str(i) in mat["markers"]:
            obj += mat["markers"][str(i)]
            imgp += c.reshape(4, 2).tolist()
            used.append(int(i))
    if len(used) < 1:
        return None
    obj, imgp = np.float64(obj), np.float64(imgp)
    flag = cv2.SOLVEPNP_IPPE if len(used) >= 1 else cv2.SOLVEPNP_ITERATIVE
    ok, rv, tv = cv2.solvePnP(obj, imgp, K, dist, flags=flag)
    rv, tv = cv2.solvePnPRefineLM(obj, imgp, K, dist, rv, tv)
    p, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    rms = float(np.sqrt(((p.reshape(-1, 2) - imgp) ** 2).sum(1).mean()))
    R, _ = cv2.Rodrigues(rv)
    return dict(R=R, t=tv.ravel(), rvec=rv, tvec=tv, cam=(-R.T @ tv).ravel(), rms=rms, markers=used,
                marker_px=[c.reshape(4, 2) for c in corners])


# ------------------------------------------------------------------------ 2. segmentation
def segment(img, pose, K, dist, mat, min_area=1500):
    """Fruit masks inside the mat. Fruit = clearly coloured pixels (paper, markers and shadows are
    colourless). Blobs of fruit that overlap in the image are split with a watershed."""
    h, w = img.shape[:2]
    mw, mh = mat["size_mm"]
    rect = np.float64([[-mw / 2, mh / 2, 0], [mw / 2, mh / 2, 0], [mw / 2, -mh / 2, 0], [-mw / 2, -mh / 2, 0]])
    poly, _ = cv2.projectPoints(rect, pose["rvec"], pose["tvec"], K, dist)
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.int32(poly.reshape(-1, 2))], 255)
    inside = cv2.erode(inside, np.ones((9, 9), np.uint8))
    # fruit = clearly coloured: distance from neutral grey in Lab (a*, b*). Paper, markers and
    # shadows are neutral; even a pale egg has a measurable chroma (~20)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.int16)
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    fruit = ((chroma > 13) & (lab[:, :, 0] > 25) & (inside > 0)).astype(np.uint8) * 255
    fruit = cv2.morphologyEx(fruit, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fruit = cv2.morphologyEx(fruit, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    blobs = split_touching(fruit, min_area)
    colourless = chroma < 7
    return [grabcut_refine(img, m, blobs, colourless) for m in blobs], inside


def split_touching(mask, min_area):
    """Watershed on the distance transform: one seed per 'bump', so two round fruit that overlap
    in the image become two blobs."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_area:
            continue
        m = (lab == k).astype(np.uint8)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        peaks = (dt >= 0.6 * dt.max()) | ((dt == cv2.dilate(dt, np.ones((31, 31), np.uint8))) & (dt > 0.45 * dt.max()))
        ns, seeds = cv2.connectedComponents(peaks.astype(np.uint8))
        if ns <= 2:
            out.append(m)
            continue
        markers = seeds.astype(np.int32) + 1
        markers[(m > 0) & (seeds == 0)] = 0                          # unknown: to be flooded
        markers[m == 0] = 1                                          # background
        cv2.watershed(cv2.cvtColor(m * 255, cv2.COLOR_GRAY2BGR), markers)
        for s in range(2, ns + 1):
            part = ((markers == s) & (m > 0)).astype(np.uint8)
            if part.sum() >= min_area:
                out.append(part)
    return out


def grabcut_refine(img, m, all_masks=(), colourless=None):
    """GrabCut seeded with: sure foreground = eroded blob, probable fg = blob, probable bg = a ring
    around it, sure bg = other fruit, colourless marker/paper pixels and everything further away."""
    x, y, w, h = cv2.boundingRect(m)
    pad = int(0.25 * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    sub, ms = img[y0:y1, x0:x1], m[y0:y1, x0:x1]
    gc = np.full(ms.shape, cv2.GC_BGD, np.uint8)
    ring = cv2.dilate(ms, np.ones((25, 25), np.uint8))
    gc[ring > 0] = cv2.GC_PR_BGD
    if colourless is not None:
        gc[(ring > 0) & colourless[y0:y1, x0:x1] & (ms == 0)] = cv2.GC_BGD
    for other in all_masks:
        if other is not m:
            gc[other[y0:y1, x0:x1] > 0] = cv2.GC_BGD
    gc[ms > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(ms, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(sub, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        out = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        out = ms
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out)
    if n > 1:                                                         # keep the main blob
        out = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    full = np.zeros(m.shape, np.uint8)
    full[y0:y1, x0:x1] = out
    return full


# ------------------------------------------------------------------------ 3. silhouette -> size
def outline_rays(mask, pose, K, dist, others=None, inside=None, step=2):
    """World-frame unit rays through the outline pixels (sub-sampled). Outline points next to
    another fruit (occlusion boundary) or the image border are not the fruit's true silhouette
    and are dropped."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2)), np.zeros((0, 3)), 0.0
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)[::step]
    h, w = mask.shape
    keep = (c[:, 0] > 3) & (c[:, 0] < w - 4) & (c[:, 1] > 3) & (c[:, 1] < h - 4)
    if others is not None:
        near = cv2.dilate(others, np.ones((21, 21), np.uint8))
        keep &= near[c[:, 1], c[:, 0]] == 0
    if inside is not None:                     # where the fruit crosses the mat edge, the mask is cut
        keep &= cv2.erode(inside, np.ones((9, 9), np.uint8))[c[:, 1], c[:, 0]] > 0
    frac = float(keep.mean()) if len(keep) else 0.0
    c = c[keep].astype(np.float64)
    # the contour runs along the inner edge of the mask; the true edge is half a pixel further out
    ctr = c.mean(0)
    c = c + 0.5 * (c - ctr) / np.linalg.norm(c - ctr, axis=1, keepdims=True)
    n = cv2.undistortPoints(c.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d = np.c_[n, np.ones(len(n))] @ pose["R"]                         # camera -> world (R^T applied)
    return c, d / np.linalg.norm(d, axis=1, keepdims=True), frac


def footprint(d, cam):
    """Lab 8 style: intersect the outline rays with the table plane z = 0."""
    t = -cam[2] / d[:, 2]
    return cam[None, :2] + d[:, :2] * t[:, None]


def tangency_residuals(params, d, cam, sphere):
    """Distance (mm-scaled) between every outline ray and the spheroid's surface, measured in the
    spheroid's unit-sphere space: a ray grazes the fruit when its distance to the centre is 1."""
    if sphere:
        x, y, a = params
        th, b = 0.0, a
    else:
        x, y, th, a, r = params                                      # b = r * a, 0.5 <= r <= 1
        b = r * a
    c = np.array([x, y, b])                                           # resting on the table
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    S = np.array([a, b, b])
    o = (Rz.T @ (cam - c)) / S
    dd = (d @ Rz) / S
    dist_line = np.linalg.norm(np.cross(o[None, :], dd), axis=1) / np.linalg.norm(dd, axis=1)
    return (dist_line - 1.0) * b


def fit_fruit(d, cam):
    fp = footprint(d, cam)
    (fx, fy), (fw, fh), fang = cv2.minAreaRect(fp.astype(np.float32))
    if fw < fh:
        fw, fh, fang = fh, fw, fang + 90
    r0 = 0.4 * fh                                                     # footprint overestimates: start smaller
    ctr = np.median(fp, 0)
    sp = least_squares(tangency_residuals, [ctr[0], ctr[1], r0], args=(d, cam, True), loss="soft_l1", f_scale=0.5)
    # spheroid: width = r * length with 0.5 <= r <= 1 (no fruit is flatter than 2:1 lying down)
    lo, hi = np.array([-1e3, -1e3, -10, 3, 0.5]), np.array([1e3, 1e3, 10, 300, 1.0])
    rad = float(np.clip(abs(sp.x[2]), 5, 250))
    starts = [np.radians(fang) % np.pi, (np.radians(fang) + np.pi / 2) % np.pi]
    el = None
    for th0 in starts:                                                # try both axis orientations
        x0 = np.clip([sp.x[0], sp.x[1], th0, 1.15 * rad, 0.85], lo + 1e-6, hi - 1e-6)
        e = least_squares(tangency_residuals, x0, args=(d, cam, False), loss="soft_l1", f_scale=0.5, bounds=(lo, hi))
        if el is None or e.cost < el.cost:
            el = e
    x, y, th, a, r = el.x
    b = r * a
    rs = np.sqrt(np.mean(sp.fun ** 2))
    re = np.sqrt(np.mean(el.fun ** 2))
    elongated = a / b > 1.08 and re < 0.8 * rs
    if elongated:
        res = dict(model="spheroid", x=x, y=y, theta=th, a=a, b=b, rms=re)
    else:
        res = dict(model="sphere", x=sp.x[0], y=sp.x[1], theta=0.0, a=sp.x[2], b=sp.x[2], rms=rs)
    res["reliable"] = bool(res["rms"] <= MAX_RMS)
    res.update(length_mm=2 * res["a"], width_mm=2 * res["b"], flat_length_mm=fw, flat_width_mm=fh,
               volume_cm3=4 / 3 * np.pi * res["a"] * res["b"] ** 2 / 1000)
    res["weight_g"] = res["volume_cm3"] * DENSITY["default"]
    return res


def measure(img, K, dist, mat, size):
    """Full pipeline on one photo (resized to the calibration size). Returns (pose, fruits)."""
    if (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    pose = mat_pose(img, K, dist, mat)
    if pose is None:
        return None, []
    out = []
    masks, inside = segment(img, pose, K, dist, mat)
    for i, m in enumerate(masks):
        others = np.zeros_like(m)
        for j, o in enumerate(masks):
            if j != i:
                others |= o
        pix, d, frac = outline_rays(m, pose, K, dist, others, inside)
        if len(d) < 30:
            continue
        if frac < MIN_OUTLINE:
            # too little of the true silhouette is visible (hidden behind another fruit, or past the
            # mat edge): one arc does not pin down a spheroid, so report it instead of guessing
            out.append(dict(model="partly hidden", visible=frac, mask=m, outline_px=pix,
                            x=float("nan"), y=float("nan")))
            continue
        f = fit_fruit(d, pose["cam"])
        f["mask"], f["outline_px"], f["visible"] = m, pix, frac
        out.append(f)
    return pose, out


# ------------------------------------------------------------------------ drawing
def spheroid_outline(f, pose, K, dist, n=180):
    """Project the fitted spheroid and return its image outline (convex hull of surface points)."""
    u, v = np.meshgrid(np.linspace(0, np.pi, 30), np.linspace(0, 2 * np.pi, 60))
    P = np.c_[(np.sin(u) * np.cos(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(u).ravel()]
    th = f["theta"]
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    X = (P * [f["a"], f["b"], f["b"]]) @ Rz.T + [f["x"], f["y"], f["b"]]
    p, _ = cv2.projectPoints(X, pose["rvec"], pose["tvec"], K, dist)
    return cv2.convexHull(p.reshape(-1, 2).astype(np.float32))


def draw(img, pose, fruits, K, dist, fs=0.75):
    out = img.copy()
    cv2.drawFrameAxes(out, K, dist, pose["rvec"], pose["tvec"], 50, 3)
    for i, f in enumerate(fruits):
        if f["model"] == "partly hidden":
            cnts, _ = cv2.findContours(f["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnts, -1, (0, 140, 255), 2, cv2.LINE_AA)
            x, y, _, _ = cv2.boundingRect(f["mask"])
            for col, th in (((0, 0, 0), 5), ((0, 180, 255), 2)):
                cv2.putText(out, f"partly hidden ({100 * f['visible']:.0f}% visible) - move it", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th, cv2.LINE_AA)
            continue
        hull = spheroid_outline(f, pose, K, dist)
        cv2.polylines(out, [np.int32(hull)], True, (0, 255, 0) if f["reliable"] else (0, 140, 255), 2, cv2.LINE_AA)
        x, y = hull.reshape(-1, 2).min(0)
        lbl = (f"{f['length_mm']:.0f} x {f['width_mm']:.0f} mm" if f["model"] == "spheroid"
               else f"D {f['length_mm']:.1f} mm")
        lbl2 = f"~{f['weight_g']:.0f} g" if f["reliable"] else "uncertain - check the photo"
        for k, t in enumerate((lbl, lbl2)):
            org = (int(x), int(y) - int(45 * fs) + int(35 * fs) * k)
            cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), int(7 * fs), cv2.LINE_AA)
            cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), int(2.7 * fs), cv2.LINE_AA)
    return out
