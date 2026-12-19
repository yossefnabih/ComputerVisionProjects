"""Score the grader against ground truth on synthetic classes (24 sheets each).

Classes: seed 381 (used to set the two fill thresholds) + seeds 7, 2026, 99 (never used for tuning).
Ablations: no contour refinement, fixed ink threshold, and +/-12 px marker error (curled paper).

Usage:  python evaluate.py            (writes results/evaluation.md; generates the classes if missing)
"""
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

import grader

CLASSES = {381: "samples", 7: "eval/seed7", 2026: "eval/seed2026", 99: "eval/seed99"}
CONFIGS = {"full pipeline": dict(),
           "no contour refinement": dict(refine=False),
           "fixed ink threshold (128)": dict(adaptive_ink=False),
           "marker error +/-12 px, with refinement": dict(marker_noise=12),
           "marker error +/-12 px, no refinement": dict(marker_noise=12, refine=False)}
CATS = ["answer", "BLANK", "MULTI", "REVIEW"]


def ensure(seed, d):
    if not os.path.exists(os.path.join(d, "ground_truth.json")):
        subprocess.run([sys.executable, "make_samples.py", "--seed", str(seed), "--out", d], check=True)


def run(d, layout, key, cfg):
    gt = json.load(open(os.path.join(d, "ground_truth.json")))
    rng = np.random.default_rng(1)
    st = Counter()
    per = defaultdict(lambda: [0, 0])
    for name, g in gt.items():
        img = cv2.imread(os.path.join(d, name))
        t0 = time.time()
        r = grader.read_sheet(img, layout, rng=rng, **cfg)
        st["time"] += time.time() - t0
        st["sheets"] += 1
        if r is None:
            for q, t in g["answers"].items():
                per[t if t in CATS else "answer"][1] += 1
            continue
        st["found"] += 1
        st["id"] += r["student_id"] == g["student_id"]
        true_score = sum(g["answers"][str(q)] == a for q, a in key.items())
        st["score"] += grader.score(r["answers"], key) == true_score
        for q, t in g["answers"].items():
            c = t if t in CATS else "answer"
            per[c][0] += r["answers"][int(q)] == t
            per[c][1] += 1
    return st, per


def main():
    layout = json.load(open("template/layout.json"))
    lines = ["# Bubble-sheet grader evaluation", "",
             "Ground truth comes from the generator. Seed 381 was used to set the two fill-ratio thresholds;",
             "seeds 7, 2026 and 99 are unseen classes.", ""]
    hdr = ("| Class | Configuration | Sheets found | Student ID correct | Answers read correctly | BLANK | MULTI | "
           "REVIEW flagged | Exact score | s/sheet |")
    lines += [hdr, "|" + "---|" * 10]
    for seed, d in CLASSES.items():
        ensure(seed, d)
        key = {int(k): v for k, v in (l.strip().split(",") for l in open(os.path.join(d, "key.csv")).readlines()[1:])}
        for label, cfg in CONFIGS.items():
            if seed != 381 and label != "full pipeline" and "marker" not in label:
                continue
            st, per = run(d, layout, key, cfg)
            tot = [sum(v[0] for v in per.values()), sum(v[1] for v in per.values())]
            f = lambda c: f"{per[c][0]}/{per[c][1]}"
            row = (f"| {seed}{' (tuning)' if seed == 381 else ''} | {label} | {st['found']}/{st['sheets']} | "
                   f"{st['id']}/{st['sheets']} | {tot[0]}/{tot[1]} ({tot[0] / tot[1]:.2%}) | {f('BLANK')} | "
                   f"{f('MULTI')} | {f('REVIEW')} | {st['score']}/{st['sheets']} | {st['time'] / st['sheets']:.2f} |")
            lines.append(row)
            print(row)
    os.makedirs("results", exist_ok=True)
    open("results/evaluation.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
