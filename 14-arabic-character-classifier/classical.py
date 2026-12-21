"""Classical baselines: kNN on raw pixels, SVM on HOG (histogram of oriented gradients)."""
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def hog_features(X):
    return np.stack([hog(x, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), feature_vector=True)
                     for x in X]).astype(np.float32)


def raw_features(X):
    return X.reshape(len(X), -1).astype(np.float32) / 255


def models():
    return {"kNN (k=3), raw pixels": (raw_features, KNeighborsClassifier(3)),
            "SVM (RBF), HOG features": (hog_features, make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")))}


if __name__ == "__main__":
    # Effect of the size/position normalisation on both baselines (writer-disjoint test set)
    import chars
    Xtr, ytr, Xte, yte = chars.load_ahcd()
    for label, (A, B) in {"original": (Xtr, Xte),
                          "normalised": (chars.normalize_all(Xtr), chars.normalize_all(Xte))}.items():
        for name, (feat, clf) in models().items():
            acc = (clf.fit(feat(A), ytr).predict(feat(B)) == yte).mean()
            print(f"{label:>10}  {name:<26} {acc:.2%}")
