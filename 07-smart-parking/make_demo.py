"""Build results/free_bays.png (timeline: truth vs this detector vs MOG2) and results/demo.gif
(side by side: this detector | MOG2 only), on the held-out clip data/seed4."""
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from parking import Mog2OnlyDetector, OccupancyDetector, draw, load_bays  # noqa: E402

DATA = "data/seed4"
FPS = 10
INK, INK2, OURS, MOG = "#191919", "#666666", "#257de0", "#f47230"   # text inks + categorical slots 1, 2


def main():
    bays, _ = load_bays(os.path.join(DATA, "bays.json"))
    gt = np.load(os.path.join(DATA, "ground_truth.npy"))
    cap = cv2.VideoCapture(os.path.join(DATA, "lot.mp4"))
    ok, f = cap.read()
    ours, mog = OccupancyDetector(bays, f.shape), Mog2OnlyDetector(bays, f.shape)
    po, pm, frames, t = [], [], [], 0
    while ok:
        so, sm = ours.update(f)[0], mog.update(f)[0]
        po.append(so)
        pm.append(sm)
        if t % 50 == 0 and t >= 100:
            a = cv2.resize(draw(f, bays, so, t, FPS), (470, 264), interpolation=cv2.INTER_AREA)
            b = cv2.resize(draw(f, bays, sm, t, FPS), (470, 264), interpolation=cv2.INTER_AREA)
            for img, lab in ((a, "this detector (edge energy)"), (b, "MOG2 background subtraction only")):
                cv2.rectangle(img, (0, 290), (470, 264), (20, 20, 20), -1)
                cv2.putText(img, lab, (8, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(np.hstack([a, np.full((264, 6, 3), 255, np.uint8), b]))
        ok, f = cap.read()
        t += 1
    po, pm = np.array(po), np.array(pm)
    imgs = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert("P", palette=Image.Palette.ADAPTIVE, colors=256,
                                                                          dither=Image.Dither.FLOYDSTEINBERG) for fr in frames]
    imgs[0].save("results/demo.gif", save_all=True, append_images=imgs[1:], duration=260, loop=0)

    # timeline chart (static PNG, light surface; one axis; legend + direct labels)
    n, s0 = len(po), 50                                   # skip the 5 s start-up (threshold calibration)
    x = np.arange(s0, n) / FPS / 60
    free_gt, free_o, free_m = 24 - gt[s0:n].sum(1), 24 - po[s0:].sum(1), 24 - pm[s0:].sum(1)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=130)
    ax.plot(x, free_gt, color="#cfcfcf", lw=6, solid_capstyle="round", label="ground truth")
    ax.plot(x, free_o, color=OURS, lw=2, label="this detector")
    ax.plot(x, free_m, color=MOG, lw=2, label="MOG2 only")
    for y, txt, c in ((free_o[-1], "this detector (blue)\nover ground truth (grey)", OURS), (free_m[-1], "MOG2 only", MOG)):
        ax.annotate(txt, (x[-1], y), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, x[-1] * 1.27)
    ax.set_ylim(0, 25)
    ax.set_xticks(range(0, int(x[-1]) + 1))
    ax.set_xlabel("time (minutes)", color=INK2)
    ax.set_ylabel("free bays (of 24)", color=INK2)
    ax.set_title("Held-out clip: free bays over time", color=INK, loc="left", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig("results/free_bays.png", facecolor="#ffffff")
    print("wrote results/demo.gif", len(imgs), "frames and results/free_bays.png")


if __name__ == "__main__":
    main()
