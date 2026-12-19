"""Build results/demo.gif: shuffled inputs -> RANSAC inlier matches -> panorama (pan across it).

Usage:  python make_demo.py   (run stitch.py on examples/boat first)
"""
import glob

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from utils import detect, resize_longest_side

W, H = 900, 420


def caption(img, text):
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        f = ImageFont.load_default()
    d.rectangle([0, 0, W, 34], fill=(25, 25, 25))
    d.text((12, 6), text, fill=(255, 255, 255), font=f)
    return im


def fit(img, w=W, h=H - 34):
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    c = np.full((h, w, 3), 30, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    c[y:y + r.shape[0], x:x + r.shape[1]] = r
    return np.vstack([np.zeros((34, w, 3), np.uint8), c])


def main():
    files = sorted(glob.glob("examples/boat/*.jpg"))
    imgs = [resize_longest_side(cv2.imread(f), 1200) for f in files]
    frames, dur = [], []
    # 1) the inputs, shuffled
    order = [3, 0, 5, 2, 4, 1]
    th = [cv2.resize(imgs[i], (290, 193)) for i in order]
    grid = np.vstack([np.hstack(th[:3]), np.hstack(th[3:])])
    frames.append(caption(fit(grid), "1. Six photos in random order")); dur.append(1800)
    # 2) inlier matches between two neighbours
    sift = cv2.SIFT_create(nfeatures=4000)
    (k1, d1), (k2, d2) = detect(imgs[3], sift), detect(imgs[4], sift)
    pairs = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), {}).knnMatch(d1, d2, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    src = np.float32([k1[m.queryIdx].pt for m in good]); dst = np.float32([k2[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    inl = [m for m, k in zip(good, mask.ravel()) if k][::6]
    vis = cv2.drawMatches(imgs[3], k1, imgs[4], k2, inl, None, matchColor=(0, 255, 0),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    frames.append(caption(fit(vis), f"2. SIFT + ratio test + RANSAC: {int(mask.sum())}/{len(good)} inliers"))
    dur.append(2200)
    # 3) pan across the panorama, then show it whole
    pano = cv2.imread("results/boat_panorama.jpg")
    s = (H - 34) / pano.shape[0]
    big = cv2.resize(pano, (int(pano.shape[1] * s), H - 34), interpolation=cv2.INTER_AREA)
    for x in np.linspace(0, big.shape[1] - W, 14).astype(int):
        frames.append(caption(np.vstack([np.zeros((34, W, 3), np.uint8), big[:, x:x + W]]),
                              "3. Cylindrical projection + multi-band blending"))
        dur.append(140)
    frames.append(caption(fit(pano), "Result: 6 photos -> one seamless panorama")); dur.append(2600)
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save("results/demo.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0)
    print("wrote results/demo.gif")


if __name__ == "__main__":
    main()
