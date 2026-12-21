"""Demo GIF and screenshot from a held-out clip (seed 2): boxes, classes, speeds and live tallies.

Usage:  python make_demo.py   ->  results/demo.gif, results/screenshot.jpg
"""
from collections import Counter as Tally

import cv2
from PIL import Image

import classifier as clf
from counter import Calibration, Counter, draw

CLIP, START, END, STEP, WIDTH = "data/seed2", 1450, 1810, 3, 480


def main():
    cap = cv2.VideoCapture(f"{CLIP}/junction.mp4")
    c = Counter(Calibration(f"{CLIP}/calibration.json"), cv2.imread(f"{CLIP}/roi.png", 0), classifier=clf.load_cnn())
    totals, seen, frames = Tally(), 0, []
    for f in range(END):
        ok, frame = cap.read()
        if not ok:
            break
        c.step(frame)
        for e in c.events[seen:]:
            if f >= START:
                totals[e["track_ref"].label()] += 1
        seen = len(c.events)
        if f >= START and f % STEP == 0:
            vis = draw(frame, c, totals)
            if f == START + 261:
                cv2.imwrite("results/screenshot.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            small = cv2.resize(vis, (WIDTH, int(vis.shape[0] * WIDTH / vis.shape[1])), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(small[..., ::-1]))
    frames[0].save("results/demo.gif", save_all=True, append_images=frames[1:], duration=int(1000 * STEP / 25), loop=0)
    print(f"results/demo.gif: {len(frames)} frames")


if __name__ == "__main__":
    main()
