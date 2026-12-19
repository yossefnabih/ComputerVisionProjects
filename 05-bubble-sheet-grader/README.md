# Automated Bubble-Sheet Exam Grader

Grades multiple-choice answer sheets from **phone photos**. It finds the sheet, flattens it, reads the
student ID and all 40 answers, scores them against a key, and produces an **item analysis** of the
exam. Ambiguous marks are **flagged for manual review instead of silently mis-graded**. It includes a
printable answer sheet (`template/sheet.pdf`) and handles blue pen, black pen and pencil.

![demo](results/demo.gif)

## Result
**96/96 sheets** graded with **every one of 3,840 answer decisions correct**: 176 blank answers,
133 double-filled answers and 116 faint marks (flagged for review) were all handled right, and
**96/96 student IDs** were read correctly. The 96 sheets are 4 synthetic classes; 3 of them were never
used for tuning. It takes **0.13 s per sheet**.

| What it shows (ablation) | Result |
|---|---|
| Full pipeline, 4 classes (3 unseen) | 3,840 / 3,840 decisions correct · 96 / 96 exact scores |
| Ink threshold fixed at 128 instead of adapting to the student's pen | only 13 / 25 faint marks flagged |
| Markers off by up to ±12 px (curled paper), **with** contour refinement | 99.7–100 % correct |
| Same marker error, **without** refinement | ≈ 85 % correct · only 9–13 / 24 exact scores |

Full table: [results/evaluation.md](results/evaluation.md).

## How it works
1. **Corner markers:**
   - adaptive threshold, then contours
   - keep blobs that are dark, square (they fill their bounding box *and* simplify to 4 corners,
     which circles don't) and surrounded by white paper
   - the 4 extreme ones are the corners
2. **Rectify:** a homography from the 4 marker centres to the template, then `warpPerspective` to a
   flat 1240×1754 sheet.
3. **Shading removal:** divide by a smooth estimate of the paper brightness, so shadows and lighting
   gradients disappear.
4. **Contour refinement:** an adaptive threshold finds the printed bubble rings as circular contours.
   A coarse-to-fine RANSAC affine (18 px, then 6 px matching radius) maps the template bubbles onto
   them, which fixes marker errors and paper curl.
5. **Fill ratio:** the share of "ink" pixels inside each bubble's inner disk (70 % of the radius, so the
   printed ring isn't counted). The ink threshold adapts to each student's pen, using the darkness of
   their filled student-ID bubbles.
6. **Decisions:**
   - **filled** at ≥ 0.75, **empty** below 0.20
   - each question becomes one letter, `BLANK`, `MULTI` (2+ filled) or `REVIEW` (a mark in between,
     such as half-filled bubbles and ticks)
   - an erased answer is light grey, so it reads as empty and the new answer counts
7. **Item analysis (stretch goal):** *facility* (the share of students who got it right) and
   *discrimination* (top 27 % minus bottom 27 % of students). It flags very hard questions (possible
   wrong key), very easy ones, and questions that don't separate strong from weak students.

## Outputs
`python grade.py` writes, for a whole class:
- `scores.csv`: student ID, score and % per sheet, plus the questions flagged for review
- `item_analysis.csv`: per question, the key, facility, discrimination, how many chose each option,
  and blank/multi/review counts
- `report.md`: the class summary and the questions that need attention
- `annotated/`: each rectified sheet marked up
  - green = correct; red = wrong, with the correct option outlined in green
  - orange box = REVIEW, purple = MULTI, grey = BLANK

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/05-bubble-sheet-grader
pip install -r requirements.txt
python grade.py --input examples --key examples/key.csv --out results/example_class
python evaluate.py                      # generates the 4 test classes and reproduces results/evaluation.md
```
**For a real exam:**
1. Print `template/sheet.pdf` (A4, 100 % scale).
2. Write the key as `question,answer` lines in a CSV.
3. Photograph each sheet from above with all 4 black squares visible.
4. Run `python grade.py --input photos --key key.csv`.

`python make_sheet.py --questions N` makes a sheet with a different number of questions.

## Test data
`make_samples.py` simulates a class:
- students have an ability and questions have a difficulty (an item-response model), so scores and
  the item analysis behave like a real exam
- marks are irregular blobs in blue pen, black pen or pencil (with graphite grain)
- it also adds blank answers, double fills, faint half-filled marks, erasures with a new answer, and a
  scribbled name
- each sheet is "photographed" with perspective, a lighting gradient, a shadow, blur, noise and JPEG
  compression; the true answers and IDs are saved

Two thresholds (filled ≥ 0.75, marker squareness) were set on class 381; classes 7, 2026 and 99 test
generalisation. Real printed sheets would be the next validation step.

## What I learned
Finding the bubbles was easy; deciding what a mark *means* was the real work. A single fill
threshold can't separate a light pencil fill from a heavy half-tick, so the grader adapts the ink
level to each student's pen and refuses to guess in the grey zone. Flagging 116 ambiguous marks for a
human is better than silently mis-grading them. The ablations also showed why the contour-refinement
step exists: without it, a 12-pixel marker error dropped accuracy from 100 % to 85 %.

## Built with
Python · OpenCV · NumPy · Pillow — CSE381 Computer Vision, MSA University
