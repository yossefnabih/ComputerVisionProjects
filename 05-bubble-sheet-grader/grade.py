"""Grade a folder of photographed answer sheets.

Usage
    python grade.py --input samples/ --key samples/key.csv --out results/class
Outputs (in --out):
    scores.csv          student ID, score, % and flagged questions per sheet
    item_analysis.csv   per question: key, facility, discrimination, answer counts, flags
    report.md           class summary + questions that need attention
    annotated/*.jpg     rectified sheet: green = correct, red = wrong (+ correct option outlined),
                        orange = REVIEW, purple = MULTI, grey ring = BLANK
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

import grader


def load_key(path):
    with open(path) as f:
        return {int(r["question"]): r["answer"].strip().upper() for r in csv.DictReader(f)}


def annotate(img, res, layout, key):
    W, H = layout["size"]
    Hm = cv2.getPerspectiveTransform(res["markers"], np.float32(layout["markers"]))
    out = cv2.warpPerspective(img, Hm, (W, H), borderValue=(255, 255, 255))
    pos = {(b["q"], b["opt"]): p for b, p in zip(layout["bubbles"], res["positions"]) if b["kind"] == "q"}
    r = layout["bubbles"][0]["r"] + 6
    for q, a in res["answers"].items():
        k = key.get(q)
        if a in "ABCDE" and len(a) == 1:
            col = (0, 170, 0) if a == k else (0, 0, 220)
            cv2.circle(out, tuple(np.int32(pos[(q, a)])), r, col, 3, cv2.LINE_AA)
            if a != k and k:
                cv2.circle(out, tuple(np.int32(pos[(q, k)])), r, (0, 170, 0), 2, cv2.LINE_AA)
        else:
            col = {"REVIEW": (0, 140, 255), "MULTI": (200, 0, 200), "BLANK": (150, 150, 150)}[a]
            x, y = pos[(q, "A")]
            cv2.putText(out, a, (int(x + 5 * 62 - 10), int(y + 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
            if a == "REVIEW":
                cv2.rectangle(out, (int(x - 25), int(y - 22)), (int(x + 4 * 62 + 25), int(y + 22)), col, 2)
    s = grader.score(res["answers"], key)
    cv2.rectangle(out, (600, 700), (1150, 745), (255, 255, 255), -1)
    cv2.putText(out, f"ID {res['student_id']}   score {s}/{len(key)}", (610, 735),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 0, 0), 2, cv2.LINE_AA)
    return out


def item_analysis(results, key, options):
    """Classical test theory: facility = share correct; discrimination = facility in the top 27 %
    of students (by total score) minus facility in the bottom 27 %."""
    scores = np.array([grader.score(r["answers"], key) for r in results])
    order = np.argsort(scores)
    k = max(1, int(round(0.27 * len(results))))
    low, high = set(order[:k]), set(order[-k:])
    rows = []
    for q, a in sorted(key.items()):
        got = [r["answers"].get(q) for r in results]
        corr = np.array([g == a for g in got])
        fac = corr.mean()
        disc = corr[list(high)].mean() - corr[list(low)].mean()
        counts = {o: got.count(o) for o in options}
        flag = []
        if fac < 0.2:
            flag.append("very hard / key?")
        if fac > 0.95:
            flag.append("very easy")
        if disc < 0.2:
            flag.append("low discrimination")
        rows.append(dict(question=q, key=a, facility=round(fac, 2), discrimination=round(disc, 2), **counts,
                         blank=got.count("BLANK"), multi=got.count("MULTI"), review=got.count("REVIEW"),
                         flag="; ".join(flag)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder (or glob) of sheet photos")
    ap.add_argument("--key", required=True, help="CSV with columns question,answer")
    ap.add_argument("--layout", default="template/layout.json")
    ap.add_argument("--out", default="results/class")
    args = ap.parse_args()
    layout = json.load(open(args.layout))
    key = load_key(args.key)
    pattern = os.path.join(args.input, "*") if os.path.isdir(args.input) else args.input
    files = sorted(f for f in glob.glob(pattern) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    os.makedirs(os.path.join(args.out, "annotated"), exist_ok=True)
    results, rows = [], []
    for f in files:
        img = cv2.imread(f)
        res = grader.read_sheet(img, layout)
        name = os.path.basename(f)
        if res is None:
            print(f"{name}: corner markers not found -> retake the photo (all 4 black squares visible)")
            rows.append(dict(file=name, student_id="", score="", percent="", review="", flags="markers not found"))
            continue
        s = grader.score(res["answers"], key)
        review = [q for q, a in res["answers"].items() if a == "REVIEW"]
        rows.append(dict(file=name, student_id=res["student_id"], score=s, percent=round(100 * s / len(key), 1),
                         review=" ".join(map(str, review)), flags="; ".join(res["flags"])))
        cv2.imwrite(os.path.join(args.out, "annotated", os.path.splitext(name)[0] + ".jpg"),
                    annotate(img, res, layout, key), [cv2.IMWRITE_JPEG_QUALITY, 85])
        results.append(res)
        print(f"{name}: ID {res['student_id']}  {s}/{len(key)}" + (f"  REVIEW q{review}" if review else ""))
    with open(os.path.join(args.out, "scores.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    items = item_analysis(results, key, layout["options"]) if results else []
    if items:
        with open(os.path.join(args.out, "item_analysis.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)
    sc = np.array([r["score"] for r in rows if r["score"] != ""], float)
    lines = [f"# Class report ({len(files)} sheets)", "",
             f"- Graded: {len(sc)} · mean {sc.mean():.1f}/{len(key)} · median {np.median(sc):.0f} · "
             f"min {sc.min():.0f} · max {sc.max():.0f}" if len(sc) else "- No sheets graded",
             f"- Sheets with questions flagged for manual review: {sum(1 for r in rows if r['review'])}", "",
             "## Questions that need attention", "", "| Q | Key | Facility | Discrimination | Flag |", "|---|---|---|---|---|"]
    lines += [f"| {i['question']} | {i['key']} | {i['facility']:.2f} | {i['discrimination']:.2f} | {i['flag']} |"
              for i in items if i["flag"]]
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(lines) + "\n")
    print(f"\nwrote scores.csv, item_analysis.csv, report.md and annotated/ to {args.out}")


if __name__ == "__main__":
    main()
