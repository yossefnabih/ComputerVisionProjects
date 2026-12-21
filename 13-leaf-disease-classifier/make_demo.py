"""Demo GIF: field-background test leaves, what each model predicts and where it looks (Grad-CAM).

Usage:  python make_demo.py   ->  results/demo.gif
"""
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

import backgrounds as bgm
import cnn
from evaluate import gradcam
from prepare_data import NAMES

T = 224
MODELS = [("standard training", "models/cnn_plain.keras"), ("background-swap training", "models/cnn_bgswap.keras")]


def tile(img, text, ok=None):
    t = cv2.resize(img, (T, T), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(t, (0, T - 26), (T - 1, T - 1), (30, 30, 30), -1)
    col = (255, 255, 255) if ok is None else ((120, 230, 120) if ok else (120, 120, 255))
    cv2.putText(t, text, (6, T - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return t


def main():
    d = np.load("data/dataset.npz")
    te = d["split"] == "test"
    X, M, y = d["X"][te], d["M"][te], d["y"][te]
    Xf = bgm.field_test_set(X, M)
    models = [(n, tf.keras.models.load_model(p)) for n, p in MODELS]
    rng = np.random.default_rng(3)
    frames = []
    for k in [2, 3, 1, 5, 4, 0, 2, 3]:
        i = int(rng.choice(np.where(y == k)[0]))
        row = [tile(Xf[i], f"true: {NAMES[y[i]]}")]
        for name, m in models:
            x = cnn.to_input(Xf[i:i + 1])[0]
            cam, c = gradcam(m, x)
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            ov = cv2.addWeighted(cv2.resize(Xf[i], (cnn.SIZE, cnn.SIZE)), 0.5, heat, 0.5, 0)
            row.append(tile(ov, NAMES[c], c == y[i]))
        head = np.full((30, T * 3 + 8, 3), 255, np.uint8)
        for j, t in enumerate(["field photo"] + [n for n, _ in models]):
            cv2.putText(head, t, (6 + j * (T + 4), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)
        body = np.hstack([np.pad(r, ((0, 0), (0, 4 if j < 2 else 0), (0, 0)), constant_values=255) for j, r in enumerate(row)])
        frames.append(Image.fromarray(np.vstack([head, body])[..., ::-1]))
    frames[0].save("results/demo.gif", save_all=True, append_images=frames[1:], duration=1800, loop=0)
    print("results/demo.gif", len(frames), "frames")


if __name__ == "__main__":
    main()
