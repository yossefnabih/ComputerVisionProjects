"""Evaluate all models on the lab test set and on the same leaves pasted onto unseen field backgrounds.

Writes results/evaluation.md, results/confusion.png and results/gradcam.png.
Usage:  python evaluate.py
"""
import os

import cv2
import matplotlib
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import backgrounds as bgm  # noqa: E402
import classical  # noqa: E402
import cnn  # noqa: E402
from prepare_data import NAMES  # noqa: E402

CNNS = {"CNN, standard augmentation": "models/cnn_plain.keras",
        "CNN + background-swap augmentation": "models/cnn_bgswap.keras"}


def gradcam(model, x, cls=None):
    """Grad-CAM (Selvaraju et al. 2017) on the last conv layer; x: one float RGB image."""
    conv = model.get_layer("last_relu").output
    grad_model = tf.keras.Model(model.inputs, [conv, model.output])
    with tf.GradientTape() as tape:
        a, p = grad_model(x[None], training=False)
        cls = int(tf.argmax(p[0])) if cls is None else cls
        score = p[:, cls]
    g = tape.gradient(score, a)[0]
    w = tf.reduce_mean(g, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(a[0] * w, axis=-1)).numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-9), (x.shape[1], x.shape[0]))
    return cam, cls


def main():
    d = np.load("data/dataset.npz")
    X, M, y, sp = d["X"], d["M"], d["y"], d["split"]
    tr, te = sp == "train", sp == "test"
    Xf = bgm.field_test_set(X[te], M[te])                         # unseen field backgrounds
    yt = y[te]
    preds = {}
    F_tr, F_lab, F_field = (classical.feature_matrix(A) for A in (X[tr], X[te], Xf))
    for name, m in classical.models().items():
        m.fit(F_tr, y[tr])
        preds[name] = (m.predict(F_lab), m.predict(F_field))
    models = {k: tf.keras.models.load_model(v) for k, v in CNNS.items() if os.path.exists(v)}
    for name, m in models.items():
        preds[name] = (m.predict(cnn.to_input(X[te]), batch_size=256, verbose=0).argmax(1),
                       m.predict(cnn.to_input(Xf), batch_size=256, verbose=0).argmax(1))
    lines = ["# Leaf-disease classifier evaluation", "",
             f"6 tomato classes (PlantVillage), {tr.sum()} training / {te.sum()} test images. **Field test** = the same",
             "test leaves cut out and pasted onto unseen cluttered backgrounds (soil, grass, mulch, stones) with uneven",
             "light and blur, so the model must recognise the disease, not the lab background.", "",
             "| Model | Lab test: accuracy | Lab test: macro-F1 | Field test: accuracy | Field test: macro-F1 |",
             "|---|---|---|---|---|"]
    for name, (pl, pf) in preds.items():
        lines.append(f"| {name} | {accuracy_score(yt, pl):.1%} | {f1_score(yt, pl, average='macro'):.3f} | "
                     f"{accuracy_score(yt, pf):.1%} | {f1_score(yt, pf, average='macro'):.3f} |")
    best = list(models)[-1] if models else list(preds)[-1]
    pl, pf = preds[best]
    lines += ["", f"Per-class F1, {best}:", "", "| Class | Lab test | Field test |", "|---|---|---|"]
    f_l, f_f = f1_score(yt, pl, average=None), f1_score(yt, pf, average=None)
    for k, n in enumerate(NAMES):
        lines.append(f"| {n} | {f_l[k]:.3f} | {f_f[k]:.3f} |")
    os.makedirs("results", exist_ok=True)
    open("results/evaluation.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    figures(models, X[te], Xf, yt, pf, best)


def figures(models, Xl, Xf, yt, pf, best):
    # confusion matrix (field test, best model): one sequential hue
    cm = confusion_matrix(yt, pf, normalize="true")
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=130)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), NAMES, rotation=35, ha="right", fontsize=8, color="#191919")
    ax.set_yticks(range(6), NAMES, fontsize=8, color="#191919")
    for i in range(6):
        for j in range(6):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if cm[i, j] > 0.55 else "#191919")
    ax.set_xlabel("predicted", color="#666666")
    ax.set_ylabel("true", color="#666666")
    ax.set_title(f"Field test, {best}", loc="left", fontsize=9.5, color="#191919")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig("results/confusion.png", facecolor="#ffffff")
    plt.close(fig)
    # Grad-CAM grid: rows = field images, columns = image | each CNN's attention
    rng = np.random.default_rng(5)
    idx = [rng.choice(np.where(yt == k)[0]) for k in (2, 3, 1, 5)]
    tiles = []
    for i in idx:
        photo = cv2.resize(Xf[i], (192, 192), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(photo, (0, 0), (191, 22), (30, 30, 30), -1)
        cv2.putText(photo, "true: " + NAMES[yt[i]], (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        row = [photo]
        for name, m in models.items():
            x = cnn.to_input(Xf[i:i + 1])[0]
            cam, c = gradcam(m, x)
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            base = cv2.resize(Xf[i], (cnn.SIZE, cnn.SIZE))
            ov = cv2.resize(cv2.addWeighted(base, 0.5, heat, 0.5, 0), (192, 192), interpolation=cv2.INTER_CUBIC)
            ok = c == yt[i]
            cv2.rectangle(ov, (0, 0), (191, 22), (30, 30, 30), -1)
            cv2.putText(ov, ("OK " if ok else "X ") + NAMES[c][:16], (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (120, 255, 120) if ok else (120, 120, 255), 1, cv2.LINE_AA)
            row.append(ov)
        tiles.append(np.hstack([np.pad(t, ((0, 4), (0, 4), (0, 0)), constant_values=255) for t in row]))
    head = np.full((28, tiles[0].shape[1], 3), 255, np.uint8)
    labels = ["field photo"] + [n.replace("CNN, ", "").replace("CNN + ", "+ ") for n in models]
    for k, t in enumerate(labels):
        cv2.putText(head, t, (6 + 196 * k, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.imwrite("results/gradcam.png", np.vstack([head] + tiles))


if __name__ == "__main__":
    main()
