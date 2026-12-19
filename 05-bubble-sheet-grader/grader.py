"""Core of the bubble-sheet grader.

read_sheet(photo, layout, template) runs:
  1. corner markers:   threshold -> contours -> dark, square, solid blobs surrounded by white paper
                       -> the 4 extreme ones (TL, TR, BR, BL)
  2. rectify:          homography marker centres -> template marker centres, warpPerspective
  3. shading removal:  divide by a smooth paper-brightness estimate (shadows, light gradient)
  4. refine:           adaptive threshold -> contour detection of the printed bubble rings ->
                       RANSAC affine from template bubble positions to detected ones
                       (fixes small marker errors and paper curl)
  5. fill ratio:       share of "ink" pixels inside each bubble's inner disk. The ink threshold
                       adapts to the student's pen (from the filled student-ID bubbles)
  6. decisions:        per question -> one letter, BLANK, MULTI (2+ filled) or REVIEW (a mark
                       that is neither clearly filled nor clearly empty: flagged, never guessed)
"""
import cv2
import numpy as np

FILLED, EMPTY = 0.75, 0.20       # fill ratio thresholds (set on seed 381, validated on other seeds)
INNER = 0.70                     # inner disk radius / bubble radius (excludes the printed ring)


# ----------------------------------------------------------------- 1. markers
def find_markers(img):
    """Return the 4 marker centres (TL, TR, BR, BL) in image pixels, or None."""
    h, w = img.shape[:2]
    s = 1000 / max(h, w)
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 25)
    # RETR_LIST, not EXTERNAL: the dark desk around the page can form one outer contour
    # that would hide the markers inside it
    cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    W = max(small.shape[:2])
    cands = []
    for c in cnts:
        area = cv2.contourArea(c)
        if not (0.008 * W) ** 2 < area < (0.06 * W) ** 2:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        if not 0.7 < rw / max(rh, 1e-6) < 1.43:
            continue
        if area / (rw * rh + 1e-6) < 0.78:                 # fills its bounding box like a square...
            continue
        approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):   # ...and has 4 corners (a circle doesn't)
            continue
        side = int(max(rw, rh))
        x0, y0 = int(cx - side), int(cy - side)
        patch = gray[max(0, y0):y0 + 2 * side, max(0, x0):x0 + 2 * side]
        inner = gray[int(cy - rh / 4):int(cy + rh / 4) + 1, int(cx - rw / 4):int(cx + rw / 4) + 1]
        if inner.size == 0 or inner.mean() > 90:            # marker itself is dark
            continue
        ring = np.percentile(patch, 90) if patch.size else 0
        if ring < 150:                                     # ...and sits on white paper
            continue
        cands.append((cx, cy))
    if len(cands) < 4:
        return None
    P = np.array(cands)
    tl, br = P[np.argmin(P.sum(1))], P[np.argmax(P.sum(1))]
    tr, bl = P[np.argmax(P[:, 0] - P[:, 1])], P[np.argmin(P[:, 0] - P[:, 1])]
    q = np.array([tl, tr, br, bl], np.float32)
    if len({tuple(p) for p in q}) < 4 or cv2.contourArea(q) < 0.15 * small.shape[0] * small.shape[1]:
        return None
    return q / s


# ----------------------------------------------------------------- 2-3. rectify + shading
def rectify(img, markers, layout):
    W, H = layout["size"]
    H_ = cv2.getPerspectiveTransform(markers, np.float32(layout["markers"]))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.warpPerspective(gray, H_, (W, H), flags=cv2.INTER_LINEAR, borderValue=255), H_


def remove_shading(gray):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bg = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k), (0, 0), 15)
    return cv2.divide(gray, bg, scale=255)


# ----------------------------------------------------------------- 4. refine with contours
def detect_bubbles(flat, r):
    """Centres of circular contours of bubble size (empty rings and filled bubbles alike)."""
    bw = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        (x, y), rad = cv2.minEnclosingCircle(c)
        if not 0.75 * r < rad < 1.35 * r:
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * np.pi * cv2.contourArea(cv2.convexHull(c)) / (per * per + 1e-6)
        if circ > 0.6:
            M = cv2.moments(cv2.convexHull(c))
            if M["m00"] > 0:
                out.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
    return np.array(out, np.float32).reshape(-1, 2)


def _fit_affine(T, P, D, max_dist):
    """Match predicted positions P to detected centres D (nearest, within max_dist) and fit a
    RANSAC affine from template positions T to the matched detections."""
    d = np.linalg.norm(P[:, None, :] - D[None, :, :], axis=2)
    j = d.argmin(1)
    ok = d[np.arange(len(P)), j] < max_dist
    if ok.sum() < 20:
        return None, None, 0
    A, inl = cv2.estimateAffine2D(T[ok], D[j[ok]], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if A is None:
        return None, None, 0
    resid = np.linalg.norm(T[ok] @ A[:, :2].T + A[:, 2] - D[j[ok]], axis=1)[inl.ravel() > 0]
    return A, float(np.median(resid)), int(inl.sum())


def refine_positions(flat, layout, passes=(18, 6)):
    """Coarse-to-fine: a wide matching radius first (survives larger marker errors, still well
    under half the bubble spacing), then a tight one from the corrected positions."""
    T = np.float32([[b["x"], b["y"]] for b in layout["bubbles"]])
    D = detect_bubbles(flat, layout["bubbles"][0]["r"])
    if len(D) < 20:
        return T, 0, None
    P, n, resid = T.copy(), 0, None
    for max_dist in passes:
        A, res, k = _fit_affine(T, P, D, max_dist)
        if A is None:
            break
        P, n, resid = (T @ A[:, :2].T + A[:, 2]).astype(np.float32), k, res
    return P, n, resid


# ----------------------------------------------------------------- 5. fill ratios
def disk_pixels(flat, x, y, rad):
    x0, y0, R = int(round(x)), int(round(y)), int(np.ceil(rad))
    patch = flat[y0 - R:y0 + R + 1, x0 - R:x0 + R + 1].astype(np.float32)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    m = ((xx - (x - x0)) ** 2 + (yy - (y - y0)) ** 2) <= rad * rad
    return patch[m[:patch.shape[0], :patch.shape[1]]]


def ink_threshold(flat, layout, pos):
    """Threshold half-way between paper and this student's ink. The ink level comes from the
    darkest bubble of each student-ID column (every column has exactly one filled bubble)."""
    r = layout["bubbles"][0]["r"] * INNER
    levels = {}
    for b, (x, y) in zip(layout["bubbles"], pos):
        if b["kind"] == "id":
            levels.setdefault(b["col"], []).append(np.median(disk_pixels(flat, x, y, r)))
    ink = np.median([min(v) for v in levels.values()]) if levels else 80
    ink = min(ink, 150)                                   # never treat light smudges as "ink"
    return (ink + 245) / 2


def fill_ratios(flat, layout, pos, thr):
    r = layout["bubbles"][0]["r"] * INNER
    return np.array([np.mean(disk_pixels(flat, x, y, r) < thr) for x, y in pos])


# ----------------------------------------------------------------- 6. decisions
def decide(fills, layout, filled=FILLED, empty=EMPTY):
    ans, sid, flags = {}, [], []
    groups = {}
    for i, b in enumerate(layout["bubbles"]):
        key = ("q", b["q"]) if b["kind"] == "q" else ("id", b["col"])
        groups.setdefault(key, []).append((b.get("opt", b.get("val")), fills[i], i))
    for (kind, k), items in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        F = [o for o, f, _ in items if f >= filled]
        A = [o for o, f, _ in items if empty <= f < filled]
        if kind == "id":
            sid.append(str(F[0]) if len(F) == 1 and not A else "?")
            continue
        if len(F) >= 2:
            ans[k] = "MULTI"
        elif len(F) == 1 and not A:
            ans[k] = F[0]
        elif not F and not A:
            ans[k] = "BLANK"
        else:
            ans[k] = "REVIEW"
    sid = "".join(sid)
    if "?" in sid:
        flags.append("student ID unreadable")
    return ans, sid, flags


def read_sheet(img, layout, refine=True, adaptive_ink=True, marker_noise=0.0, rng=None):
    """marker_noise (px, evaluation only): random error added to the detected marker centres,
    to simulate curled paper / a marker partly in shadow."""
    markers = find_markers(img)
    if markers is None:
        return None
    if marker_noise:
        markers = markers + (rng or np.random.default_rng(0)).uniform(-marker_noise, marker_noise, markers.shape).astype(np.float32)
    warped, _ = rectify(img, markers, layout)
    flat = remove_shading(warped)
    pos = np.float32([[b["x"], b["y"]] for b in layout["bubbles"]])
    n_ref, resid = 0, None
    if refine:
        pos, n_ref, resid = refine_positions(flat, layout)
    thr = ink_threshold(flat, layout, pos) if adaptive_ink else 128
    fills = fill_ratios(flat, layout, pos, thr)
    answers, sid, flags = decide(fills, layout)
    return dict(answers=answers, student_id=sid, flags=flags, fills=fills, positions=pos,
                flat=flat, markers=markers, n_refined=n_ref, residual=resid, ink_threshold=thr)


def score(answers, key):
    return sum(answers.get(q) == a for q, a in key.items())
