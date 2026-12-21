"""Build results/demo.gif (every 3rd frame of the AR output) and results/screenshot.jpg."""
import json

import cv2
import numpy as np
from PIL import Image

import ar
from run_ar import hud


def main():
    meta = json.load(open("data/seq1/poses.json"))
    K, dist = np.array(meta["K"]), np.array(meta["dist"])
    cap = cv2.VideoCapture("data/seq1/video.mp4")
    tr = ar.Tracker(K, dist, fps=meta["fps"])
    tex = ar.panel_texture()
    frames, shots, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        p = tr.update(f)
        out = hud(ar.draw_overlay(f, p["rvec"], p["tvec"], K, dist, tex) if p else f.copy(), p)
        if i % 3 == 0:
            small = cv2.resize(out, (360, 480), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        if i in (20, 95, 150):
            shots.append(cv2.resize(out, (450, 600), interpolation=cv2.INTER_AREA))
        i += 1
    frames = [fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=256, dither=Image.Dither.FLOYDSTEINBERG) for fr in frames]
    frames[0].save("results/demo.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    cv2.imwrite("results/screenshot.jpg", np.hstack([np.pad(s, ((0, 0), (0, 6), (0, 0)), constant_values=255) for s in shots]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote results/demo.gif", len(frames), "frames and results/screenshot.jpg")


if __name__ == "__main__":
    main()
