"""Read handwritten Arabic from a photo (letters written separately, as on boxed forms).

Usage:  python read.py photo.jpg [more.jpg ...] [--chars]   (--chars: the photo is ONE letter)
Prints the text with per-letter confidence and saves an annotated copy to results/read/.
Letters below 0.90 confidence are marked with "?" for review.
"""
import argparse
import os

import cv2
import numpy as np
from tensorflow import keras

import chars
import reader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--chars", action="store_true", help="each photo holds a single letter")
    ap.add_argument("--model", default="models/ahcd_cnn.keras")
    a = ap.parse_args()
    model = keras.models.load_model(a.model)
    os.makedirs("results/read", exist_ok=True)
    for path in a.images:
        img = cv2.imread(path)
        if img is None:
            raise SystemExit(f"cannot read {path}")
        if a.chars:
            x = chars.normalize(reader.binarize(img))
            p = model.predict(x[None, ..., None], verbose=0)[0]
            top = np.argsort(-p)[:3]
            print(f"{os.path.basename(path)}: " + ", ".join(f"{chars.LETTERS[k]} ({chars.NAMES[k]}) {p[k]:.0%}" for k in top))
            continue
        text, boxes, conf = reader.read(img, model)
        marked = "".join(c if q >= 0.9 else "?" for c, q in zip(text, conf))
        print(f"{os.path.basename(path)}: {text}" + (f"   (low confidence: {marked})" if "?" in marked else ""))
        out = img.copy()
        for (x0, y0, x1, y1), q in zip(boxes, conf):
            cv2.rectangle(out, (x0, y0), (x1, y1), (60, 160, 60) if q >= 0.9 else (40, 40, 220), 2)
        cv2.imwrite(os.path.join("results/read", os.path.splitext(os.path.basename(path))[0] + "_read.png"), out)


if __name__ == "__main__":
    main()
