"""Evaluate the character classifiers on the held-out AHCD test writers, then the word reader
on word photos built from those same unseen writers.

Writes results/evaluation.md, results/confusion.png and results/words.png.
Usage:  python make_words.py   (once)  then  python evaluate.py
"""
import json
import os

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorflow import keras  # noqa: E402

import chars  # noqa: E402
import classical  # noqa: E402
import reader  # noqa: E402


DIFF = {frozenset(("teh", "theh")): "2 vs 3 dots", frozenset(("dal", "thal")): "one dot",
        frozenset(("reh", "zain")): "one dot", frozenset(("hah", "khah")): "one dot",
        frozenset(("jeem", "hah")): "one dot", frozenset(("feh", "qaf")): "1 vs 2 dots, tail depth",
        frozenset(("thal", "zain")): "same dot, angle vs curve", frozenset(("sad", "dad")): "one dot",
        frozenset(("tah", "zah")): "one dot", frozenset(("ain", "ghain")): "one dot",
        frozenset(("beh", "teh")): "dot below vs 2 above", frozenset(("seen", "sheen")): "3 dots"}


def main():
    d = np.load("data/ahcd_norm.npz")
    Xtr, ytr, Xte, yte = d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    preds = {}
    for name, (feat, clf) in classical.models().items():
        clf.fit(feat(Xtr), ytr)
        preds[name] = clf.predict(feat(Xte))
        print(name, "done")
    model = keras.models.load_model("models/ahcd_cnn.keras")
    P = model.predict(Xte[..., None], batch_size=512, verbose=0)
    preds["CNN (this repo, ~300k params)"] = P.argmax(1)
    lines = ["# Arabic handwritten character evaluation", "",
             f"AHCD: {len(ytr)} training images, {len(yte)} test images. Test images come from **writers not in the training set**.",
             "", "| Model | Accuracy | Macro-F1 |", "|---|---|---|"]
    for name, p in preds.items():
        lines.append(f"| {name} | {accuracy_score(yte, p):.2%} | {f1_score(yte, p, average='macro'):.3f} |")
    lines.append("| _Published CNN (El-Sawy et al. 2017)_ | _94.9%_ | |")
    p = P.argmax(1)
    cm = confusion_matrix(yte, p)
    off = [(cm[i, j] + cm[j, i], i, j) for i in range(28) for j in range(i + 1, 28)]
    off.sort(reverse=True)
    lines += ["", "Most-confused letter pairs (CNN, both directions):", "", "| Pair | Errors | Difference |", "|---|---|---|"]
    for n, i, j in off[:6]:
        lines.append(f"| {chars.LETTERS[i]} / {chars.LETTERS[j]} ({chars.NAMES[i]} / {chars.NAMES[j]}) | {n} | "
                     f"{DIFF.get(frozenset((chars.NAMES[i], chars.NAMES[j])), '')} |")
    conf = P.max(1)
    keep = conf >= 0.9
    lines += ["", f"Confidence: {keep.mean():.1%} of test letters get confidence ≥ 0.90, and those are "
              f"{(p[keep] == yte[keep]).mean():.2%} correct; the remaining {1 - keep.mean():.1%} are "
              f"{(p[~keep] == yte[~keep]).mean():.1%} correct (flag them for review)."]
    # word reader
    gt = json.load(open("data/words/ground_truth.json"))
    errs = chars_total = words_ok = seg_ok = 0
    shown = []
    for k, (name, truth) in enumerate(gt.items()):
        img = cv2.imread(os.path.join("data/words", name))
        text, boxes, cf = reader.read(img, model)
        e = reader.edit_distance(text, truth)
        errs += e
        chars_total += len(truth)
        words_ok += e == 0
        seg_ok += len(boxes) == len(truth)
        if k < 6:
            shown.append((img, boxes, text, truth))
    lines += ["", "## Word reader", "",
              f"{len(gt)} word photos (40 everyday words, letters written separately), made from **test-writer** letters "
              "with paper texture, uneven light, tilt, blur, noise and JPEG compression.", "",
              "| Metric | Result |", "|---|---|",
              f"| Letter segmentation (right number of letters) | {seg_ok / len(gt):.1%} |",
              f"| Character error rate (CER) | {errs / chars_total:.1%} |",
              f"| Words read exactly right | {words_ok / len(gt):.1%} |"]
    os.makedirs("results", exist_ok=True)
    open("results/evaluation.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    confusion_figure(cm)
    words_figure(shown)


def confusion_figure(cm):
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=130)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(28), chars.NAMES, rotation=90, fontsize=6.5, color="#191919")
    ax.set_yticks(range(28), chars.NAMES, fontsize=6.5, color="#191919")
    ax.set_xlabel("predicted", color="#666666")
    ax.set_ylabel("true", color="#666666")
    ax.set_title("CNN on unseen writers (row-normalised)", loc="left", fontsize=9.5, color="#191919")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig("results/confusion.png", facecolor="#ffffff")
    plt.close(fig)


def words_figure(shown):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(arabic_font(), 26)
    small = ImageFont.truetype(arabic_font(), 15)
    tiles = []
    for img, boxes, text, truth in shown:
        v = img.copy()
        for n, (x0, y0, x1, y1) in enumerate(boxes):
            cv2.rectangle(v, (x0, y0), (x1, y1), (60, 140, 230), 1)
        v = cv2.resize(v, (420, int(420 * v.shape[0] / v.shape[1])))
        canvas = Image.new("RGB", (420, v.shape[0] + 42), "white")
        canvas.paste(Image.fromarray(v[..., ::-1]), (0, 0))
        dr = ImageDraw.Draw(canvas)
        ok = text == truth
        dr.text((410, v.shape[0] + 6), shape(text), font=font, fill=(20, 120, 60) if ok else (190, 40, 40), anchor="ra")
        dr.text((8, v.shape[0] + 14), "read correctly" if ok else "true:", font=small, fill=(110, 110, 110))
        if not ok:
            dr.text((52, v.shape[0] + 8), shape(truth), font=font, fill=(110, 110, 110))
        tiles.append(np.array(canvas))
    H = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, H - t.shape[0] + 6), (0, 6), (0, 0)), constant_values=255) for t in tiles]
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite("results/words.png", grid[..., ::-1])


def arabic_font():
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("no font with Arabic glyphs found")


def shape(text):
    """Pillow with libraqm shapes and orders Arabic itself; without it, show isolated letters reversed."""
    from PIL import features
    return text if features.check("raqm") else text[::-1]


if __name__ == "__main__":
    main()
