"""Alphabet, dataset loading and the shared character normalisation."""
import os
import subprocess
import zipfile

import cv2
import numpy as np

# AHCD label order (1-28 in the CSVs -> 0-27 here)
LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
NAMES = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain", "seen", "sheen",
         "sad", "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yeh"]
REPO = "https://github.com/mloey/Arabic-Handwritten-Characters-Dataset.git"
NORM, BOX = 32, 22          # normalised image size and the size of the character's longest side


def load_ahcd(root="data/ahcd"):
    """AHCD (El-Sawy, Loey & El-Bakry 2017): 16,800 characters, 60 writers, writer-disjoint
    train (13,440) / test (3,360) split. White ink on black, 32 x 32, stored column-major."""
    if not os.path.isdir(root):
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, root], check=True)
    csv = os.path.join(root, "csv")
    if not os.path.isdir(csv):
        with zipfile.ZipFile(os.path.join(root, "Arabic Handwritten Characters Dataset CSV.zip")) as z:
            z.extractall(csv)
    rd = lambda n, t: np.loadtxt(os.path.join(csv, n), delimiter=",", dtype=t)
    Xtr = rd("csvTrainImages 13440x1024.csv", np.uint8).reshape(-1, 32, 32).transpose(0, 2, 1)
    Xte = rd("csvTestImages 3360x1024.csv", np.uint8).reshape(-1, 32, 32).transpose(0, 2, 1)
    ytr = rd("csvTrainLabel 13440x1.csv", int) - 1
    yte = rd("csvTestLabel 3360x1.csv", int) - 1
    return Xtr, ytr, Xte, yte


def normalize(img, thr=128):
    """White-on-black character -> NORM x NORM, longest side BOX px, centred on its bounding box.
    Used for the dataset AND for crops cut out of photos, so both look the same to the model."""
    ys, xs = np.nonzero(img > thr)
    out = np.zeros((NORM, NORM), np.uint8)
    if len(xs) == 0:
        return out
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = BOX / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = (NORM - nh) // 2, (NORM - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = crop
    return out


def normalize_all(X):
    return np.stack([normalize(x) for x in X])
