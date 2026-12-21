"""Cluttered 'field' backgrounds and compositing, for robustness testing and augmentation.

PlantVillage photos are taken on a plain lab background. A real phone photo of a leaf has soil,
grass, other leaves, mulch, shadows and uneven light behind it. field_background() makes such
textures procedurally; composite() pastes a masked leaf onto one, with a lighting change and a
little blur. Two different random streams are used: one for training augmentation, one (with
different palettes) for the field TEST set, so the test backgrounds are never seen in training.
"""
import cv2
import numpy as np

SIZE = 128

# BGR palettes: soil, dry grass, mulch, concrete, green foliage, dark earth, wooden crate
PALETTES_TRAIN = [((40, 60, 90), (70, 100, 140)), ((60, 140, 160), (90, 170, 190)), ((30, 50, 80), (50, 80, 120)),
                  ((120, 120, 120), (170, 170, 165)), ((40, 110, 50), (70, 150, 80))]
PALETTES_TEST = [((25, 40, 55), (60, 85, 115)), ((70, 120, 150), (110, 160, 200)), ((50, 95, 45), (85, 140, 75)),
                 ((90, 100, 110), (140, 150, 160)), ((45, 75, 110), (95, 135, 180))]


def _noise(rng, size, scale):
    n = rng.normal(0, 1, (size // scale + 3, size // scale + 3)).astype(np.float32)
    n = cv2.resize(n, (size + 3 * scale, size + 3 * scale), interpolation=cv2.INTER_CUBIC)[:size, :size]
    return n / (n.std() + 1e-6)


def field_background(rng, test=False, size=SIZE):
    pal = (PALETTES_TEST if test else PALETTES_TRAIN)[rng.integers(5)]
    a, b = np.array(pal[0], np.float32), np.array(pal[1], np.float32)
    t = 0.5 * _noise(rng, size, 16) + 0.35 * _noise(rng, size, 5) + 0.25 * _noise(rng, size, 2)
    t = np.clip(0.5 + 0.25 * t, 0, 1)[..., None]
    img = a * (1 - t) + b * t
    # clutter: blurry blobs (stones, other leaves, twigs)
    for _ in range(rng.integers(3, 9)):
        c = tuple(int(v) for v in rng.integers(0, size, 2))
        col = (a + b) / 2 * rng.uniform(0.5, 1.4) if rng.random() < 0.6 else np.array([45, 130, 60]) * rng.uniform(0.6, 1.2)
        ax = (int(rng.integers(4, 26)), int(rng.integers(3, 14)))
        layer = np.zeros((size, size), np.float32)
        cv2.ellipse(layer, c, ax, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.8, 2.5))[..., None]
        img = img * (1 - layer) + col * layer
    return np.clip(img, 0, 255)


def composite(rng, leaf, mask, test=False):
    """Leaf (uint8 BGR) + mask -> leaf on a field background, with light change, shadow and blur.
    The leaf is also randomly scaled, rotated and shifted so it is not always centred."""
    size = leaf.shape[0]
    bg = field_background(rng, test, size)
    s = rng.uniform(0.75, 1.0)
    ang = rng.uniform(-30, 30)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), ang, s)
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * size
    lf = cv2.warpAffine(leaf, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mk = cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    mk = cv2.GaussianBlur(mk, (0, 0), 0.8)[..., None]
    # soft drop shadow
    sh = cv2.GaussianBlur(np.roll(mk[..., 0], (3, 3), (0, 1)), (0, 0), 3)[..., None]
    bg = bg * (1 - 0.35 * sh)
    out = lf.astype(np.float32) * mk + bg * (1 - mk)
    # lighting: global gain + colour cast + gradient
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    g = rng.uniform(-1, 1, 2)
    light = rng.uniform(0.75, 1.2) * (1 + 0.25 * ((xx - 0.5) * g[0] + (yy - 0.5) * g[1]))
    out = out * light[..., None] * rng.uniform(0.92, 1.08, 3)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.9))
    out += rng.normal(0, rng.uniform(1, 4), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def field_test_set(X, M, seed=2026):
    """Deterministic 'field' version of a set of leaves (unseen test palettes)."""
    rng = np.random.default_rng(seed)
    return np.stack([composite(rng, x, m, test=True) for x, m in zip(X, M)])
