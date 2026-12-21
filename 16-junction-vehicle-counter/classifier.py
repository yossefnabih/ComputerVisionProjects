"""Vehicle-type classifiers for the detection crops.

* size-only baseline: random forest on the box's size in metres (area, width, height) and aspect
* CNN: small network trained from scratch on 64 x 64 crops (ImageNet weights were not reachable
  from the build machine; with internet, swapping in a MobileNetV3 backbone is a two-line change)

Train:  python classifier.py --crops data/crops_seed1.npz
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

CLASSES = ["car", "motorcycle", "bus", "truck"]


def size_baseline(G, y):
    return RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(G, y)


def build_cnn():
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = keras.Input((64, 64, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    for f in (24, 48, 96):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    m = keras.Model(inp, out, name="vehicle_cnn")
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def augment(X, rng):
    """Brightness / colour jitter, small shifts and horizontal flips (vehicles look the same mirrored)."""
    X = X.astype(np.float32)
    n = len(X)
    X *= rng.uniform(0.75, 1.25, (n, 1, 1, 1))
    X += rng.normal(0, 8, (n, 1, 1, 3))
    flip = rng.random(n) < 0.5
    X[flip] = X[flip, :, ::-1]
    sh = rng.integers(-4, 5, (n, 2))
    X = np.stack([np.roll(x, tuple(s), axis=(0, 1)) for x, s in zip(X, sh)])
    # recolour half the crops (hue rotation by channel permutation) so paint colour is not a shortcut
    perm = rng.random(n) < 0.5
    X[perm] = X[perm][..., rng.permutation(3)]
    return np.clip(X, 0, 255)


def train_cnn(X, y, ids, epochs=14, seed=0):
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    # validation split BY VEHICLE, so near-identical crops of one vehicle never straddle the split
    u = np.unique(ids)
    val_ids = set(rng.choice(u, len(u) // 6, replace=False))
    va = np.array([i in val_ids for i in ids])
    m = build_cnn()
    counts = np.bincount(y[~va], minlength=4)
    cw = {k: float(len(y[~va]) / (4 * max(1, counts[k]))) for k in range(4)}
    best, best_w = -1, None
    for e in range(epochs):
        idx = rng.permutation(np.where(~va)[0])
        losses = []
        for k in range(0, len(idx), 1024):                     # augment in chunks to keep memory low
            part = idx[k:k + 1024]
            h = m.fit(augment(X[part], rng), y[part], batch_size=64, epochs=1, verbose=0, class_weight=cw)
            losses.append(h.history["loss"][0])
        acc = float((m.predict(X[va], batch_size=256, verbose=0).argmax(1) == y[va]).mean())
        print(f"epoch {e + 1:2d}  loss {np.mean(losses):.3f}  val acc (unseen vehicles) {acc:.3f}", flush=True)
        if acc >= best:
            best, best_w = acc, m.get_weights()
        if e == epochs // 2:
            m.optimizer.learning_rate.assign(3e-4)
    m.set_weights(best_w)
    return m, best


def load_cnn(path="models/vehicle_cnn.keras"):
    """Returns classify(crops, geometry) -> class probabilities (geometry is unused by the CNN)."""
    import tensorflow as tf
    m = tf.keras.models.load_model(path)
    return lambda crops, geom=None: m(tf.constant(np.asarray(crops, np.float32)), training=False).numpy()


def as_classifier(rf):
    """Wrap the size-only random forest in the same interface."""
    return lambda crops, geom: rf.predict_proba(geom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/crops_seed1.npz")
    ap.add_argument("--epochs", type=int, default=14)
    a = ap.parse_args()
    d = np.load(a.crops)
    m, acc = train_cnn(d["X"], d["y"], d["ids"], a.epochs)
    import os
    os.makedirs("models", exist_ok=True)
    m.save("models/vehicle_cnn.keras")
    json.dump({"classes": CLASSES, "val_acc_unseen_vehicles": acc, "crops": int(len(d["y"]))},
              open("models/vehicle_cnn.json", "w"), indent=1)
    print("saved models/vehicle_cnn.keras")


if __name__ == "__main__":
    main()
