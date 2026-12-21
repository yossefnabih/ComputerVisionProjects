"""Animated demo: the reader finds each letter (right to left) and the text builds up.

Usage:  python make_demo.py   ->  results/demo.gif
"""
import json

import cv2
from PIL import Image, ImageDraw, ImageFont
from tensorflow import keras

import reader

W, IH = 560, 220


def main():
    model = keras.models.load_model("models/ahcd_cnn.keras")
    gt = json.load(open("data/words/ground_truth.json"))
    names = ["word_000.jpg", "word_003.jpg", "word_013.jpg", "word_017.jpg", "word_025.jpg"]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    frames, durations = [], []
    for name in names:
        img = cv2.imread(f"data/words/{name}")
        text, boxes, conf = reader.read(img, model)
        s = min(W / img.shape[1], IH / img.shape[0])
        fit = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        base = cv2.copyMakeBorder(fit, 0, IH - fit.shape[0], (W - fit.shape[1]) // 2,
                                  W - fit.shape[1] - (W - fit.shape[1]) // 2, cv2.BORDER_REFLECT)
        ox = (W - fit.shape[1]) // 2
        for k in range(len(boxes) + 1):
            v = base.copy()
            for n, (x0, y0, x1, y1) in enumerate(boxes[:k]):
                col = (60, 140, 230) if n < k - 1 else (40, 90, 240)
                cv2.rectangle(v, (ox + int(x0 * s), int(y0 * s)), (ox + int(x1 * s), int(y1 * s)), col, 2, cv2.LINE_AA)
            canvas = Image.new("RGB", (W, v.shape[0] + 60), "white")
            canvas.paste(Image.fromarray(v[..., ::-1]), (0, 0))
            d = ImageDraw.Draw(canvas)
            d.text((W - 12, v.shape[0] + 8), text[:k], font=font, fill=(25, 25, 25), anchor="ra")
            info = "segmenting..." if k == 0 else (f"letter {k}: {conf[k - 1]:.0%} confident" if k < len(boxes)
                                                    else ("read correctly" if text == gt[name] else "check"))
            d.text((12, v.shape[0] + 22), info, font=small, fill=(110, 110, 110))
            frames.append(canvas)
            durations.append(1400 if k == len(boxes) else 450)
    frames[0].save("results/demo.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False)
    print("results/demo.gif", len(frames), "frames")


if __name__ == "__main__":
    main()
