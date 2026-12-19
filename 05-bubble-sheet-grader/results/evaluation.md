# Bubble-sheet grader evaluation

Ground truth comes from the generator. Seed 381 was used to set the two fill-ratio thresholds;
seeds 7, 2026 and 99 are unseen classes.

| Class | Configuration | Sheets found | Student ID correct | Answers read correctly | BLANK | MULTI | REVIEW flagged | Exact score | s/sheet |
|---|---|---|---|---|---|---|---|---|---|
| 381 (tuning) | full pipeline | 24/24 | 24/24 | 960/960 (100.00%) | 40/40 | 36/36 | 25/25 | 24/24 | 0.13 |
| 381 (tuning) | no contour refinement | 24/24 | 24/24 | 959/960 (99.90%) | 40/40 | 36/36 | 25/25 | 23/24 | 0.11 |
| 381 (tuning) | fixed ink threshold (128) | 24/24 | 24/24 | 941/960 (98.02%) | 40/40 | 36/36 | 13/25 | 21/24 | 0.13 |
| 381 (tuning) | marker error +/-12 px, with refinement | 24/24 | 24/24 | 959/960 (99.90%) | 40/40 | 36/36 | 25/25 | 24/24 | 0.13 |
| 381 (tuning) | marker error +/-12 px, no refinement | 24/24 | 17/24 | 818/960 (85.21%) | 38/40 | 35/36 | 24/25 | 9/24 | 0.11 |
| 7 | full pipeline | 24/24 | 24/24 | 960/960 (100.00%) | 39/39 | 30/30 | 29/29 | 24/24 | 0.13 |
| 7 | marker error +/-12 px, with refinement | 24/24 | 23/24 | 958/960 (99.79%) | 39/39 | 30/30 | 29/29 | 23/24 | 0.13 |
| 7 | marker error +/-12 px, no refinement | 24/24 | 16/24 | 820/960 (85.42%) | 36/39 | 26/30 | 29/29 | 9/24 | 0.11 |
| 2026 | full pipeline | 24/24 | 24/24 | 960/960 (100.00%) | 49/49 | 24/24 | 32/32 | 24/24 | 0.13 |
| 2026 | marker error +/-12 px, with refinement | 24/24 | 21/24 | 957/960 (99.69%) | 49/49 | 24/24 | 32/32 | 23/24 | 0.13 |
| 2026 | marker error +/-12 px, no refinement | 24/24 | 18/24 | 815/960 (84.90%) | 43/49 | 21/24 | 31/32 | 12/24 | 0.11 |
| 99 | full pipeline | 24/24 | 24/24 | 960/960 (100.00%) | 48/48 | 43/43 | 30/30 | 24/24 | 0.13 |
| 99 | marker error +/-12 px, with refinement | 24/24 | 23/24 | 960/960 (100.00%) | 48/48 | 43/43 | 30/30 | 24/24 | 0.12 |
| 99 | marker error +/-12 px, no refinement | 24/24 | 18/24 | 821/960 (85.52%) | 45/48 | 36/43 | 29/30 | 13/24 | 0.10 |
