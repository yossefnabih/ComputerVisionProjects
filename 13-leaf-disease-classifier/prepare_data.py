"""Download 6 tomato classes of PlantVillage (CC BY-SA 3.0) and build a cached, split dataset.

- sparse git clone of only the 6 class folders from github.com/spMohanty/PlantVillage-Dataset
- every image resized to 128 x 128, stored in data/dataset.npz with a fixed stratified split
  70 % train / 15 % validation / 15 % test (seed 381)
- a leaf mask per image (the lab background is plain and low-saturation): used to paste test leaves
  onto cluttered "field" backgrounds and for background-swap augmentation

Usage:  python prepare_data.py            (needs git; ~165 MB download)
"""
import glob
import os
import subprocess

import cv2
import numpy as np

CLASSES = ["Tomato___healthy", "Tomato___Bacterial_spot", "Tomato___Early_blight",
           "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot"]
NAMES = ["healthy", "bacterial spot", "early blight", "late blight", "leaf mold", "septoria leaf spot"]
SIZE = 128
REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"


def download(root):
    if os.path.isdir(os.path.join(root, "raw", "color", CLASSES[0])):
        return
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPO, root], check=True)
    subprocess.run(["git", "-C", root, "sparse-checkout", "set"] + [f"raw/color/{c}" for c in CLASSES], check=True)


def leaf_mask(img):
    """Leaf = saturated or clearly coloured pixels; the lab background is grey/dark and unsaturated.
    Largest component, holes filled, edges smoothed."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, -1)                      # fill holes (lesions inside)
    return cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def main():
    root = os.path.join("data", "plantvillage")
    download(root)
    X, M, y, files = [], [], [], []
    for k, c in enumerate(CLASSES):
        for f in sorted(glob.glob(os.path.join(root, "raw", "color", c, "*"))):
            img = cv2.imread(f)
            if img is None:
                continue
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            X.append(img)
            M.append(leaf_mask(img))
            y.append(k)
            files.append(os.path.basename(f))
    X, M, y = np.array(X), np.array(M), np.array(y)
    rng = np.random.default_rng(381)
    split = np.empty(len(y), "U5")
    for k in range(len(CLASSES)):
        idx = rng.permutation(np.where(y == k)[0])
        a, b = int(0.70 * len(idx)), int(0.85 * len(idx))
        split[idx[:a]], split[idx[a:b]], split[idx[b:]] = "train", "val", "test"
    np.savez_compressed(os.path.join("data", "dataset.npz"), X=X, M=M, y=y, split=split, files=np.array(files))
    for s in ("train", "val", "test"):
        print(s, (split == s).sum(), np.bincount(y[split == s], minlength=len(CLASSES)))


if __name__ == "__main__":
    main()
