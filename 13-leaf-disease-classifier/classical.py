"""Classical baseline: hand-crafted colour + texture features -> kNN / SVM.

Features per image (whole image, no mask, as in deployment):
  * colour: 2-D hue x saturation histogram (18 x 4) + mean/std of H, S, V and of Lab a*, b*
  * texture: uniform LBP histograms at two scales (P=8, R=1 and P=16, R=2) on the grey image
"""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    hs = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel()
    hs /= hs.sum() + 1e-9
    mom = [hsv[:, :, c].mean() for c in range(3)] + [hsv[:, :, c].std() for c in range(3)] + \
          [lab[:, :, c].mean() for c in (1, 2)] + [lab[:, :, c].std() for c in (1, 2)]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tex = []
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(g, P, R, "uniform")
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
        tex.append(h / h.sum())
    return np.concatenate([hs, np.array(mom) / 255.0, *tex]).astype(np.float32)


def feature_matrix(X):
    return np.stack([features(x) for x in X])


def models():
    return {"kNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
            "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))}
