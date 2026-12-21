"""Evaluate counting, classification and speed on the held-out clips (seeds 2 and 3).

A counted event is correct when a ground-truth vehicle crossed the SAME line within 2.5 s;
events and ground truth are matched one-to-one (Hungarian on time difference).

Writes results/evaluation.md and results/counts.png.
Usage:  python evaluate.py              (full table, ablations included; ~10 min on 2 CPU cores)
"""
import json
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import classifier as clf
from counter import CLASSES, Calibration, Counter

CLIPS = ["data/seed2", "data/seed3"]


def run(clip, classify, **kw):
    cal = Calibration(f"{clip}/calibration.json")
    roi = cv2.imread(f"{clip}/roi.png", 0)
    c = Counter(cal, roi, classifier=classify, **kw)
    cap = cv2.VideoCapture(f"{clip}/junction.mp4")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        c.step(frame)
    return c.finish()


def gt_events(clip):
    gt = json.load(open(f"{clip}/ground_truth.json"))
    b = dict(np.load(f"{clip}/boxes.npz"))
    ev = []
    for v in gt["vehicles"]:
        if v["exit"] is None:
            continue
        sel = (b["id"] == v["id"]) & (np.abs(b["frame"] - v["frame"]) <= 12)
        ev.append(dict(line=v["exit"], frame=v["frame"], cls=v["cls"],
                       speed_kmh=float(b["v"][sel].mean() * 3.6) if sel.any() else None))
    return ev


def match(pred, gt, fps=25, tol=2.5):
    pairs = []
    for line in {e["line"] for e in gt} | {e["line"] for e in pred}:
        P = [i for i, e in enumerate(pred) if e["line"] == line]
        G = [j for j, e in enumerate(gt) if e["line"] == line]
        if not P or not G:
            continue
        cost = np.array([[abs(pred[i]["frame"] - gt[j]["frame"]) for j in G] for i in P], float)
        cost[cost > tol * fps] = 1e6
        r, c = linear_sum_assignment(cost)
        pairs += [(P[i], G[j]) for i, j in zip(r, c) if cost[i, j] < 1e6]
    return pairs


def score(pred, gt):
    pairs = match(pred, gt)
    tp = len(pairs)
    p, r = tp / max(1, len(pred)), tp / max(1, len(gt))
    cls_ok = [pred[i]["cls"] == gt[j]["cls"] for i, j in pairs]
    sp = [(pred[i]["speed_kmh"], gt[j]["speed_kmh"]) for i, j in pairs
          if pred[i]["speed_kmh"] is not None and gt[j]["speed_kmh"] is not None]
    lines = sorted({e["line"] for e in gt})
    per_line = {L: (sum(e["line"] == L for e in pred), sum(e["line"] == L for e in gt)) for L in lines}
    return dict(n_pred=len(pred), n_gt=len(gt), precision=p, recall=r, f1=2 * p * r / max(1e-9, p + r),
                cls_acc=float(np.mean(cls_ok)) if cls_ok else 0.0, pairs=pairs,
                speed_mae=float(np.mean([abs(a - b) for a, b in sp])) if sp else None,
                per_line=per_line)


def main():
    os.makedirs("results", exist_ok=True)
    cnn = clf.load_cnn()
    crops = np.load("data/crops_seed1.npz")
    rf = clf.as_classifier(clf.size_baseline(crops["G"], crops["y"]))
    configs = {
        "Full pipeline (CNN classes)": dict(classify=cnn),
        "Size-only classes (random forest on metres)": dict(classify=rf),
        "No shadow removal": dict(classify=cnn, remove_shadows=False),
        "No morphology": dict(classify=cnn, morphology=False),
    }
    gts = {c: gt_events(c) for c in CLIPS}
    rows, keep = [], {}
    for name, kw in configs.items():
        res = []
        for clip in CLIPS:
            pred = run(clip, **kw)
            res.append((pred, gts[clip], score(pred, gts[clip])))
            print(name, clip, {k: v for k, v in res[-1][2].items() if k not in ("pairs", "per_line")}, flush=True)
        keep[name] = res
        rows.append((name, res))
    L = ["# Junction counter evaluation", "",
         "Two held-out 3-minute clips (seeds 2 and 3: different camera pose, sun angle, traffic and vehicles from",
         "the training clip). A count is correct when a real vehicle crossed the same exit line within 2.5 s.", "",
         "| Configuration | Clip | Counted / true | Count precision | Count recall | Count F1 | Class accuracy | Speed error |",
         "|---|---|---|---|---|---|---|---|"]
    for name, res in rows:
        for clip, (_, _, s) in zip(CLIPS, res):
            sp = f"{s['speed_mae']:.1f} km/h" if s["speed_mae"] is not None else "-"
            L.append(f"| {name} | {clip.split('/')[-1]} | {s['n_pred']} / {s['n_gt']} | {s['precision']:.1%} | "
                     f"{s['recall']:.1%} | {s['f1']:.1%} | {s['cls_acc']:.1%} | {sp} |")
    # per-class tallies, full pipeline, both clips
    full = keep["Full pipeline (CNN classes)"]
    L += ["", "Per-class tallies, full pipeline, both clips together:", "",
          "| Class | Counted | True | Correctly classified (of matched) |", "|---|---|---|---|"]
    cm = np.zeros((4, 4), int)
    for pred, gt, s in full:
        for i, j in s["pairs"]:
            cm[CLASSES.index(gt[j]["cls"]), CLASSES.index(pred[i]["cls"]) if pred[i]["cls"] in CLASSES else 0] += 1
    for k, c in enumerate(CLASSES):
        n_pred = sum(e["cls"] == c for pred, _, _ in full for e in pred)
        n_gt = sum(e["cls"] == c for _, gt, _ in full for e in gt)
        L.append(f"| {c} | {n_pred} | {n_gt} | {cm[k, k]} / {cm[k].sum()} |")
    L += ["", "Confusion (rows = true, columns = predicted; matched events): " + ", ".join(CLASSES), "", "```"]
    L += ["  ".join(f"{x:4d}" for x in row) for row in cm]
    L += ["```"]
    open("results/evaluation.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    chart(full)


def chart(full):
    """Counted vs true per exit line and class, full pipeline, both clips summed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines = ["south", "east", "north", "west"]
    pc = {(L, c): 0 for L in lines for c in CLASSES}
    gc = dict(pc)
    for pred, gt, _ in full:
        for e in pred:
            if e["cls"] in CLASSES:
                pc[(e["line"], e["cls"])] += 1
        for e in gt:
            gc[(e["line"], e["cls"])] += 1
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.0), dpi=130, sharey=True)
    for ax, L in zip(axes, lines):
        x = np.arange(4)
        ax.bar(x - 0.2, [gc[(L, c)] for c in CLASSES], 0.38, color="#b8c4d6", label="true")
        ax.bar(x + 0.2, [pc[(L, c)] for c in CLASSES], 0.38, color="#2a5d9f", label="counted")
        ax.set_xticks(x, ["car", "moto", "bus", "truck"], fontsize=8, color="#444444")
        ax.set_title(f"{L} exit", loc="left", fontsize=9, color="#191919")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#cccccc")
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("results/counts.png", facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    main()
