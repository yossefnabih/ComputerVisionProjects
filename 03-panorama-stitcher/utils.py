"""Helper functions for the N-image panorama stitcher.

Pipeline: SIFT -> FLANN + ratio test -> RANSAC homography -> pick a reference image
-> chain transforms along a maximum spanning tree -> inverse warping
-> multi-band (Laplacian pyramid) or feather blending -> crop empty borders.

Two projections:
  planar       one homography per image onto the reference plane (narrow views, flat scenes)
  cylindrical  every image is first wrapped onto a cylinder of radius f (focal length estimated
               from the homographies); a camera turning on the spot then becomes a simple shift,
               so wide panoramas no longer blow up at the edges.
"""
import cv2
import numpy as np


def resize_longest_side(img, max_size=1200):
    """Downscale so the longest side is at most max_size (keeps aspect ratio)."""
    h, w = img.shape[:2]
    s = max_size / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def detect(img, sift):
    """SIFT keypoints + descriptors on the grayscale image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return sift.detectAndCompute(gray, None)


def match_pair(f1, f2, ratio=0.75, ransac_thresh=3.0, min_inliers=20, model="homography"):
    """Match two images' features and fit a transform mapping image 1 -> image 2.

    model: 'homography' (8 dof) or 'affine' (similarity: shift + rotation + scale, used on
    cylinder-warped images). Returns (T 3x3, n_inliers, n_good) or (None, 0, n_good).
    """
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return None, 0, 0
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))   # KD-tree
    pairs = flann.knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 4:
        return None, 0, len(good)
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    if model == "affine":
        A, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh)
        H = None if A is None else np.vstack([A, [0, 0, 1]])
    else:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    n_in = int(mask.sum()) if mask is not None else 0
    if H is None or n_in < min_inliers:
        return None, n_in, len(good)
    return H, n_in, len(good)


def _focals_from_h(h):
    """Closed-form focal lengths from a homography of a purely rotating camera
    (same formula as OpenCV's detail::focalsFromHomography; Szeliski & Shum 1997).
    h = 9 entries of H, in coordinates centred on the principal point."""
    def solve(d1, d2, v1, v2):
        if v1 < v2:
            v1, v2, d1, d2 = v2, v1, d2, d1
        if v1 > 0 and v2 > 0:
            return np.sqrt(v1 if abs(d1) > abs(d2) else v2)
        return np.sqrt(v1) if v1 > 0 else None
    d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
    f1 = solve(d1, d2, -(h[0] * h[1] + h[3] * h[4]) / d1 if d1 else -1,
               (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2 if d2 else -1)
    d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    f0 = solve(d1, d2, -h[2] * h[5] / d1 if d1 else -1, (h[5] ** 2 - h[2] ** 2) / d2 if d2 else -1)
    return f0, f1


def estimate_focal(graph, shape, default):
    """Median focal length implied by the pairwise homographies."""
    h, w = shape[:2]
    C = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
    fs = []
    for (i, j), (H, _, _) in graph.items():
        if i < j:
            Hc = np.linalg.inv(C) @ H @ C           # principal point at the origin
            f0, f1 = _focals_from_h((Hc / Hc[2, 2]).ravel())
            if f0 and f1:
                fs.append(np.sqrt(f0 * f1))
    return float(np.median(fs)) if fs else float(default)


def to_cylinder(img, f):
    """Inverse-map the image onto a cylinder of radius f (pixels) around the camera."""
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    theta_max = np.arctan(cx / f)
    out_w = int(np.ceil(2 * f * theta_max))
    xs, ys = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(h, dtype=np.float32))
    theta = (xs - out_w / 2) / f
    map_x = (f * np.tan(theta) + cx).astype(np.float32)
    map_y = ((ys - cy) / np.cos(theta) + cy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def build_graph(features, **kw):
    """Match every pair. Returns dict (i, j) -> (H_i_to_j, inliers, good)."""
    n = len(features)
    graph = {}
    for i in range(n):
        for j in range(i + 1, n):
            H, n_in, n_good = match_pair(features[i], features[j], **kw)
            if H is not None:
                graph[(i, j)] = (H, n_in, n_good)
                graph[(j, i)] = (np.linalg.inv(H), n_in, n_good)
    return graph


def homographies_to_reference(n, graph):
    """Automatic ordering: maximum spanning tree on inlier counts (Prim).

    The reference is the image with the most total inliers (usually the middle
    one). Every other image gets H_i -> reference by chaining homographies along
    the tree. Images that match nothing are left out (H = None).
    """
    score = [sum(v[1] for (a, _), v in graph.items() if a == i) for i in range(n)]
    ref = int(np.argmax(score))
    H_to_ref = [None] * n
    H_to_ref[ref] = np.eye(3)
    order = [ref]
    while True:
        best = None
        for (a, b), (H_ab, n_in, _) in graph.items():
            # a not placed yet, b placed  ->  H_a->ref = H_b->ref @ H_a->b
            if H_to_ref[a] is None and H_to_ref[b] is not None:
                if best is None or n_in > best[2]:
                    best = (a, b, n_in, H_ab)
        if best is None:
            break
        a, b, _, H_ab = best
        H_to_ref[a] = H_to_ref[b] @ H_ab
        H_to_ref[a] /= H_to_ref[a][2, 2]
        order.append(a)
    return ref, H_to_ref, order


def warp_all(images, H_to_ref, max_canvas=8000, valid_masks=None):
    """Warp every image onto one canvas. Returns (warped images, valid masks, distance maps)."""
    corners = []
    for img, H in zip(images, H_to_ref):
        if H is None:
            continue
        h, w = img.shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(c, H))
    pts = np.concatenate(corners).reshape(-1, 2)
    xmin, ymin = np.floor(pts.min(0)).astype(int)
    xmax, ymax = np.ceil(pts.max(0)).astype(int)
    W, Hc = xmax - xmin, ymax - ymin
    if W > max_canvas or Hc > max_canvas:
        raise RuntimeError(f"Canvas {W}x{Hc} is too large: a homography is degenerate "
                           "(too little overlap or too wide a field of view).")
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    warped, valid, dist = [], [], []
    for k, (img, H) in enumerate(zip(images, H_to_ref)):
        if H is None:
            continue
        v = valid_masks[k] if valid_masks is not None else np.full(img.shape[:2], 255, np.uint8)
        warped.append(cv2.warpPerspective(img, T @ H, (W, Hc)))
        m = cv2.warpPerspective(v, T @ H, (W, Hc), flags=cv2.INTER_NEAREST) > 127
        valid.append(m)
        # distance to the image's own border: large in the middle of a photo
        dist.append(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5))
    return warped, valid, dist


def blend_feather(warped, valid, dist):
    """Weighted average, weight = distance to border. Smooth seams, but misaligned detail ghosts."""
    acc = np.zeros(warped[0].shape, np.float32)
    wsum = np.zeros(warped[0].shape[:2], np.float32)
    for img, d in zip(warped, dist):
        acc += img.astype(np.float32) * d[..., None]
        wsum += d
    return (acc / np.maximum(wsum, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)


def seam_labels(valid, dist):
    """Each canvas pixel belongs to ONE image: the one whose border is farthest away.
    That puts every seam in the middle of the overlap."""
    lab = np.argmax(np.stack(dist), axis=0)
    lab[~np.any(np.stack(valid), axis=0)] = -1
    return lab


def blend_hard(warped, valid, dist):
    """No blending: copy each pixel from its seam-label image (reference for sharpness)."""
    lab = seam_labels(valid, dist)
    out = np.zeros_like(warped[0])
    for k, img in enumerate(warped):
        out[lab == k] = img[lab == k]
    return out


def _fill_outside(img, m, sigma=12):
    """Push valid colours into the invalid area (normalised convolution), so the black outside
    an image does not bleed into its low-frequency bands."""
    mf = m.astype(np.float32)
    num = cv2.GaussianBlur(img.astype(np.float32) * mf[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(mf, (0, 0), sigma)[..., None]
    fill = num / np.maximum(den, 1e-4)
    return np.where(m[..., None], img.astype(np.float32), fill)


def blend_multiband(warped, valid, dist, levels=5):
    """Burt & Adelson multi-band blending with Laplacian pyramids.
    Low frequencies are mixed over a wide band (no visible seam); high frequencies switch
    within a couple of pixels (no ghosting)."""
    h, w = warped[0].shape[:2]
    lab = seam_labels(valid, dist)
    step = 2 ** levels
    H2, W2 = -(-h // step) * step, -(-w // step) * step          # pad to a multiple of 2^levels
    pad = lambda a: cv2.copyMakeBorder(a, 0, H2 - h, 0, W2 - w, cv2.BORDER_REFLECT)
    acc = None
    wsum = None
    for k, img in enumerate(warped):
        g = pad(_fill_outside(img, valid[k]))
        m = pad((lab == k).astype(np.float32))
        gp_img, gp_m = [g], [m]
        for _ in range(levels):
            gp_img.append(cv2.pyrDown(gp_img[-1]))
            gp_m.append(cv2.pyrDown(gp_m[-1]))
        lp = [gp_img[i] - cv2.pyrUp(gp_img[i + 1], dstsize=gp_img[i].shape[1::-1]) for i in range(levels)]
        lp.append(gp_img[-1])
        if acc is None:
            acc = [np.zeros_like(x) for x in lp]
            wsum = [np.zeros_like(x) for x in gp_m]
        for i in range(levels + 1):
            acc[i] += lp[i] * gp_m[i][..., None]
            wsum[i] += gp_m[i]
    bands = [a / np.maximum(ws, 1e-6)[..., None] for a, ws in zip(acc, wsum)]
    out = bands[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=bands[i].shape[1::-1]) + bands[i]
    out = out[:h, :w].clip(0, 255).astype(np.uint8)
    out[lab < 0] = 0
    return out


BLENDERS = {"multiband": blend_multiband, "feather": blend_feather, "none": blend_hard}


def warp_and_blend(images, H_to_ref, max_canvas=8000, valid_masks=None, blend="multiband"):
    """Warp all images onto the reference plane and blend them."""
    warped, valid, dist = warp_all(images, H_to_ref, max_canvas, valid_masks)
    pano = BLENDERS[blend](warped, valid, dist)
    return pano, np.any(np.stack(valid), axis=0).astype(np.uint8) * 255


def crop_to_content(pano, valid):
    """Crop to the bounding box of valid pixels."""
    x, y, w, h = cv2.boundingRect(valid)
    return pano[y:y + h, x:x + w]


def crop_to_rectangle(pano, valid, max_empty=0.002):
    """Shrink the box from its worst side until every border row/column is (almost) fully valid,
    removing the black wedges left by warping."""
    m = (valid > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(m)
    t, b, l, r = y, y + h - 1, x, x + w - 1
    while t < b and l < r:
        bad = {"t": 1 - m[t, l:r + 1].mean(), "b": 1 - m[b, l:r + 1].mean(),
               "l": 1 - m[t:b + 1, l].mean(), "r": 1 - m[t:b + 1, r].mean()}
        side, worst = max(bad.items(), key=lambda kv: kv[1])
        if worst <= max_empty:
            break
        if side == "t": t += 1
        elif side == "b": b -= 1
        elif side == "l": l += 1
        else: r -= 1
    return pano[t:b + 1, l:r + 1]
