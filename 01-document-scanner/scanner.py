"""Core document-scanner functions.

find_document()  ->  4 page corners, using three strategies in order:
    1. contours:  Canny edges (text removed first) -> largest convex 4-sided contour
    2. hough:     HoughLines on the edge map -> two line families -> outermost lines
                  -> their 4 intersections  (works when the outline is broken)
    3. min-rect:  minimum-area rectangle around the largest blob (last resort)
warp_document()  ->  homography + warpPerspective to a flat rectangle
enhance()        ->  'bw' (scan look), 'gray' or 'color', with shading removed
"""
import cv2
import numpy as np

WORK = 800          # detection runs on an 800 px copy; corners are scaled back
MIN_CONTRAST = 8.0  # minimum Lab colour difference across every page side


# ----------------------------------------------------------------------- helpers
def order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                   # clockwise in image coords, starts near left
    tl = np.argmin(pts.sum(1))                   # top-left has the smallest x + y
    return np.roll(pts, -tl, axis=0)


def quad_ok(q, img_area, min_frac=0.12):
    """Plausibility check: convex, big enough, no extreme angles."""
    q = q.reshape(4, 2).astype(np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    if not min_frac * img_area < cv2.contourArea(q) < 0.97 * img_area:
        return False
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if abs(cos) > 0.6:                       # corner angle outside ~53..127 degrees
            return False
    return True


def edge_maps(small):
    """Edge maps on several channels. A big morphological close first wipes out
    the text, so only the page outline survives."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)
    chans = {"gray": cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
             "sat": 255 - hsv[:, :, 1],          # paper is unsaturated, desks often are not
             "L": lab[:, :, 0]}
    out = {}
    for name, ch in chans.items():
        ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, k, iterations=2)
        ch = cv2.GaussianBlur(ch, (5, 5), 0)
        v = np.median(ch)                        # automatic Canny thresholds
        e = cv2.Canny(ch, int(max(10, 0.4 * v)), int(min(255, 1.0 * v + 30)))
        out[name] = cv2.dilate(e, np.ones((3, 3), np.uint8))
        if name != "sat":                        # low-contrast desks: fixed low thresholds
            out[name + "-low"] = cv2.dilate(cv2.Canny(ch, 8, 24), np.ones((3, 3), np.uint8))
    return out


# -------------------------------------------------------------- strategy 1
def by_contours(edges, area):
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.05):
            q = cv2.approxPolyDP(hull, eps * peri, True)
            if len(q) == 4 and quad_ok(q, area):
                return q.reshape(4, 2).astype(np.float32)
    return None


# -------------------------------------------------------------- strategy 2
def _fit_side(edges, rho, theta, band=4):
    """Least-squares line through the edge pixels within `band` px of a Hough line.
    Returns (point, unit direction)."""
    ys, xs = np.nonzero(edges)
    d = np.abs(xs * np.cos(theta) + ys * np.sin(theta) - rho)
    sel = d < band
    if sel.sum() < 20:
        p0 = np.array([rho * np.cos(theta), rho * np.sin(theta)])
        return p0, np.array([-np.sin(theta), np.cos(theta)])
    vx, vy, x0, y0 = cv2.fitLine(np.c_[xs[sel], ys[sel]].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def _intersect(l1, l2):
    (p, r), (q, s) = l1, l2
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-6:
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
    return p + t * r


def by_hough(edges, area):
    """Page = two families of roughly parallel lines. In each family, take the
    strongest line on each side, refit it to its edge pixels, intersect."""
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.15 * min(edges.shape)))
    if lines is None or len(lines) < 4:
        return None
    lines = lines[:80, 0]                        # sorted by votes (strongest first)
    th = lines[:, 1]
    a2 = np.c_[np.cos(2 * th), np.sin(2 * th)].astype(np.float32)   # fold theta so pi ~ 0
    _, lab, _ = cv2.kmeans(a2, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01),
                           5, cv2.KMEANS_PP_CENTERS)
    sides = []
    for k in (0, 1):
        idx = np.where(lab.ravel() == k)[0]
        if len(idx) < 2:
            return None
        L = lines[idx]
        t = np.arctan2(np.mean(np.sin(2 * L[:, 1])), np.mean(np.cos(2 * L[:, 1]))) / 2
        rho = L[:, 0] * np.cos(L[:, 1] - t)      # signed offset along the family normal
        if rho.max() - rho.min() < 0.2 * min(edges.shape):
            return None                          # only one side of the page was found
        mid = (rho.max() + rho.min()) / 2
        for side in (rho < mid, rho >= mid):
            r0, t0 = L[np.where(side)[0][0]]     # first = most votes
            sides.append(_fit_side(edges, r0, t0))
    pts = [_intersect(a, b) for a in sides[:2] for b in sides[2:]]
    if any(p is None for p in pts):
        return None
    q = order_corners(np.array(pts))
    h, w = edges.shape
    if (q < [-0.05 * w, -0.05 * h]).any() or (q > [1.05 * w, 1.05 * h]).any():
        return None
    return q if quad_ok(q, area) else None


# -------------------------------------------------------------- strategy 3
def by_min_rect(edges, area):
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.12 * area:
        return None
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)


# ----------------------------------------------------------------------- public
def side_contrast(lab, q, off=5, n=40):
    """Weakest side of the quad: median Lab colour difference |inside - outside| across
    each side. A real page differs from the desk along ALL four sides; texture quads do not."""
    h, w = lab.shape[:2]
    c = q.mean(0)
    scores = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = np.linspace(0.1, 0.9, n)[:, None]
        p = a + t * (b - a)
        nrm = np.array([-(b - a)[1], (b - a)[0]]) / (np.linalg.norm(b - a) + 1e-9)
        if np.dot(nrm, (a + b) / 2 - c) < 0:
            nrm = -nrm                            # make the normal point outwards
        pin, pout = p - off * nrm, p + off * nrm
        ok = ((pout >= 0) & (pout < [w, h])).all(1)
        if ok.sum() < n // 4:
            scores.append(0.0)                    # side hugs the image border
            continue
        vi = lab[pin[ok, 1].astype(int).clip(0, h - 1), pin[ok, 0].astype(int).clip(0, w - 1)].astype(float)
        vo = lab[pout[ok, 1].astype(int), pout[ok, 0].astype(int)].astype(float)
        scores.append(float(np.median(np.linalg.norm(vi - vo, axis=1))))
    return min(scores)


def find_document(img, return_debug=False):
    """Return (corners TL,TR,BR,BL in original pixels, method name) or (None, 'none')."""
    h, w = img.shape[:2]
    s = WORK / max(h, w)
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    area = small.shape[0] * small.shape[1]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    lab = cv2.merge([cv2.morphologyEx(lab[:, :, i], cv2.MORPH_CLOSE, k, iterations=2) for i in range(3)])
    maps = edge_maps(small)
    cands = []
    for method, fn in (("contours", by_contours), ("hough", by_hough)):
        for e in maps.values():
            q = fn(e, area)
            if q is not None:
                q = order_corners(q)
                cands.append((side_contrast(lab, q), method, q))
    if not cands:
        q = next((r for r in (by_min_rect(e, area) for e in maps.values()) if r is not None), None)
        if q is None:
            return (None, "none", []) if return_debug else (None, "none")
        cands = [(0.0, "min-rect", order_corners(q))]
    # every side must stand out from the desk; among those, take the OUTERMOST quad
    # (inner quads such as an ID card's header band also have strong sides)
    best = max(c[0] for c in cands)
    good = [c for c in cands if c[0] >= max(MIN_CONTRAST, 0.12 * best)] or [max(cands, key=lambda c: c[0])]
    score, method, q = max(good, key=lambda c: cv2.contourArea(c[2]))
    q = refine_corners(img, q / s)
    return (q, method, cands) if return_debug else (q, method)


def refine_corners(img, q, win=None):
    """Snap each corner to the strongest nearby corner response at full resolution."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    win = win or max(5, int(0.006 * max(img.shape[:2])))
    q = q.reshape(-1, 1, 2).astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    h, w = gray.shape
    inside = ((q[:, 0] > win) & (q[:, 0] < [w - win, h - win])).all(1)
    if inside.any():
        refined = cv2.cornerSubPix(gray, q[inside].copy(), (win, win), (-1, -1), crit)
        # accept the refinement only if it stays close (protects against snapping to text)
        moved = np.linalg.norm(refined - q[inside], axis=2).ravel()
        sub = q[inside]
        sub[moved < 1.5 * win] = refined[moved < 1.5 * win]
        q[inside] = sub
    return q.reshape(4, 2)


PAPER = {"a4": 297 / 210, "letter": 11 / 8.5, "id": 85.6 / 54.0}


def output_size(q, paper=None):
    """Output size from the corner geometry, or forced to a known paper ratio."""
    tl, tr, br, bl = q
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if paper:
        r = PAPER[paper]
        long_side = max(w, h)
        w, h = (long_side / r, long_side) if h >= w else (long_side, long_side / r)
    return int(round(w)), int(round(h))


def warp_document(img, q, paper=None):
    w, h = output_size(q, paper)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC)
    m = max(2, round(0.006 * min(w, h)))           # trim the 1-2 px of desk along the edges
    return out[m:h - m, m:w - m]


def remove_shading(gray):
    """Divide by a smooth estimate of the paper brightness -> flat white background."""
    k = max(15, (min(gray.shape) // 25) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    return cv2.divide(gray, bg, scale=255)


def enhance(warped, mode="bw"):
    if mode == "color":
        # keep the colours: white-patch balance (paper -> white) + CLAHE on lightness only
        ref = np.percentile(warped.reshape(-1, 3), 95, axis=0)
        bal = cv2.convertScaleAbs(warped * (245.0 / np.maximum(ref, 1)))
        lab = cv2.cvtColor(bal, cv2.COLOR_BGR2Lab)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    flat = remove_shading(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    if mode == "gray":
        return flat
    block = max(15, (min(flat.shape) // 40) | 1)
    local = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 12)
    # adaptive thresholding hollows out thick/bold strokes (their neighbourhood is all ink),
    # so a pixel is also ink if it is dark globally (Otsu)
    _, glob = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.bitwise_and(local, glob)


def scan(img, mode="bw", paper=None):
    """Full pipeline. Returns (scanned image, corners, method)."""
    q, method = find_document(img)
    if q is None:
        h, w = img.shape[:2]
        q = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])   # whole image
    return enhance(warp_document(img, q, paper), mode), q, method
