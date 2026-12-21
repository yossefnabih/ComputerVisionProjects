"""Word reader: photo of a word written as separate letters -> Arabic text.

  1. binarise (adaptive threshold, ink -> white) and remove specks
  2. connected components; components whose horizontal extents overlap belong to one letter
     (dots and hamza are separate components above/below the letter body)
  3. each letter -> the same normalisation as the training data -> CNN
  4. letters are read right to left
"""
import cv2
import numpy as np

import chars


def binarize(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.GaussianBlur(g, (3, 3), 0)
    block = max(15, (min(g.shape) // 6) | 1)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 15)
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def segment(bw, min_area=None):
    """Return letter groups: list of (x0, y0, x1, y1, component-label list), left to right."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw)
    h = bw.shape[0]
    min_area = min_area or max(6, int(0.00015 * bw.size))
    comps = [(st[k, 0], st[k, 1], st[k, 0] + st[k, 2], st[k, 1] + st[k, 3], k)
             for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area and st[k, 3] < 0.95 * h]
    comps.sort(key=lambda c: c[0])
    groups = []
    for c in comps:
        if groups:
            g = groups[-1]
            # horizontal overlap with the current group (with a 2 px tolerance) -> same letter
            if c[0] <= g[2] + 2 and c[2] >= g[0] - 2:
                groups[-1] = (min(g[0], c[0]), min(g[1], c[1]), max(g[2], c[2]), max(g[3], c[3]), g[4] + [c[4]])
                continue
        groups.append((c[0], c[1], c[2], c[3], [c[4]]))
    return groups, lab


def crops(bw, groups, lab):
    """Normalised 32 x 32 image per letter, using only that letter's own components."""
    out = []
    for x0, y0, x1, y1, ks in groups:
        m = np.isin(lab[y0:y1, x0:x1], ks).astype(np.uint8) * 255
        out.append(chars.normalize(m))
    return np.stack(out) if out else np.zeros((0, chars.NORM, chars.NORM), np.uint8)


def read(img, model):
    """Returns (text, letter boxes right-to-left, per-letter confidence)."""
    bw = binarize(img)
    groups, lab = segment(bw)
    X = crops(bw, groups, lab)
    if not len(X):
        return "", [], []
    P = model.predict(X[..., None], verbose=0)
    order = np.argsort([-(g[0] + g[2]) for g in groups])            # right to left
    text = "".join(chars.LETTERS[P[i].argmax()] for i in order)
    return text, [groups[i][:4] for i in order], [float(P[i].max()) for i in order]


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
