# Lane detector evaluation

| Clip | Configuration | Frames | Raw both-lane detection | Tracked | Jitter (px/frame) |
|---|---|---|---|---|---|
| solidWhiteRight | full (colour mask + smoothing) | 221 | 100.0 % | 100.0 % | 0.78 |
| solidWhiteRight | no colour mask | 221 | 100.0 % | 100.0 % | 0.73 |
| solidWhiteRight | no smoothing | 221 | 100.0 % | 100.0 % | 2.69 |
| solidWhiteRight | edges only (no mask, no smoothing) | 221 | 100.0 % | 100.0 % | 2.55 |
| solidWhiteRight | full, simulated NIGHT | 221 | 100.0 % | 100.0 % | 0.80 |
| solidWhiteRight | no colour mask, simulated NIGHT | 221 | 100.0 % | 100.0 % | 0.73 |
| solidYellowLeft | full (colour mask + smoothing) | 681 | 100.0 % | 100.0 % | 0.76 |
| solidYellowLeft | no colour mask | 681 | 100.0 % | 100.0 % | 0.72 |
| solidYellowLeft | no smoothing | 681 | 100.0 % | 100.0 % | 3.10 |
| solidYellowLeft | edges only (no mask, no smoothing) | 681 | 100.0 % | 100.0 % | 2.74 |
| solidYellowLeft | full, simulated NIGHT | 681 | 100.0 % | 100.0 % | 0.74 |
| solidYellowLeft | no colour mask, simulated NIGHT | 681 | 100.0 % | 100.0 % | 0.71 |
| challenge | full (colour mask + smoothing) | 251 | 100.0 % | 100.0 % | 2.17 |
| challenge | no colour mask | 251 | 95.6 % | 100.0 % | 2.35 |
| challenge | no smoothing | 251 | 100.0 % | 100.0 % | 7.97 |
| challenge | edges only (no mask, no smoothing) | 251 | 95.6 % | 95.6 % | 9.58 |
| challenge | full, simulated NIGHT | 251 | 100.0 % | 100.0 % | 2.25 |
| challenge | no colour mask, simulated NIGHT | 251 | 86.1 % | 90.4 % | 1.72 |

Lateral offset (full configuration): solidWhiteRight: mean 0.14 m, max 0.32 m, solidYellowLeft: mean 0.15 m, max 0.36 m, challenge: mean 0.22 m, max 0.40 m

## Lane-departure warning vs ground truth (simulated drift, known shift)

| Clip | Frames | Offset error (mean) | Offset error (95th pct) | Max true offset | Frames that should warn | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| solidWhiteRight | 221 | 0.049 m | 0.078 m | 0.91 m | 120 | 94.8% | 91.7% | 93.2% |
| solidYellowLeft | 678 | 0.054 m | 0.086 m | 0.94 m | 249 | 95.3% | 89.2% | 92.1% |
| challenge | 251 | 0.052 m | 0.092 m | 0.87 m | 102 | 92.5% | 96.1% | 94.2% |

## Hand-checked accuracy (contact_sheet.py)

Every 10th frame (every 20th for solidYellowLeft) was drawn with the detected lane and checked by eye:
the frame counts as correct when both red lines sit on the real lane markings.

| Clip | Condition | Frames checked | Correct |
|---|---|---|---|
| solidWhiteRight | day | 23 | 23 |
| solidYellowLeft | day | 35 | 35 |
| challenge | day: curve, bright concrete, tree shadows | 26 | 26 |
| challenge | simulated night | 26 | 26 |
| **Total** | | **110** | **110 (100 %)** |

Limitation: the model is a straight line per side, so on the curve in `challenge` the line follows the
near part of the marking and cuts the inside of the bend further ahead.
