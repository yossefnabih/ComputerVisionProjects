"""Diagnose tomato-leaf photos and show where the model looked.

Usage:  python predict.py photo1.jpg [photo2.jpg ...] [--model models/cnn_bgswap.keras] [--out results/predictions]
Prints the top-3 classes per photo and saves the photo with a Grad-CAM heat map next to it.
Works best on one leaf filling most of the frame.
"""
import argparse
import os

import cv2
import numpy as np
import tensorflow as tf

import cnn
from evaluate import gradcam
from prepare_data import NAMES, SIZE


def load(path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    h, w = img.shape[:2]
    s = min(h, w)                                                  # centre square crop
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="models/cnn_bgswap.keras")
    ap.add_argument("--out", default="results/predictions")
    a = ap.parse_args()
    model = tf.keras.models.load_model(a.model)
    os.makedirs(a.out, exist_ok=True)
    for path in a.images:
        img = load(path)
        x = cnn.to_input(img[None])[0]
        p = model(x[None], training=False).numpy()[0]
        top = np.argsort(-p)[:3]
        print(os.path.basename(path) + ": " + ", ".join(f"{NAMES[k]} {p[k]:.0%}" for k in top))
        cam, _ = gradcam(model, x, int(top[0]))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        small = cv2.resize(img, (cnn.SIZE, cnn.SIZE))
        ov = cv2.resize(cv2.addWeighted(small, 0.5, heat, 0.5, 0), (256, 256), interpolation=cv2.INTER_CUBIC)
        panel = np.hstack([cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC), ov])
        cv2.rectangle(panel, (0, 0), (511, 24), (30, 30, 30), -1)
        cv2.putText(panel, f"{NAMES[top[0]]}  {p[top[0]]:.0%}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, os.path.splitext(os.path.basename(path))[0] + "_diagnosis.png"), panel)


if __name__ == "__main__":
    main()
