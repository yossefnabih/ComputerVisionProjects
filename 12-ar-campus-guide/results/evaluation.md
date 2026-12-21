# AR campus guide evaluation

Rendered hand-held videos (my phone's Lab 8 calibration, 720x960, 30 fps, +/-35 deg sweeps, 380-720 mm,
hand tremor, motion blur, a hand covering part of the sign for 25 % of the frames). Errors against the
renderer's exact camera pose. Overlay error = mean distance between where the 3-D panel/arrow corners are
drawn and where they should be.

| Video | Pose method | Frames with a pose (held) | ...while the hand covers the sign | Rotation error (median) | Translation error (median) | Overlay error (median / 95th pct) | Pose flips (> 10 deg) | Jitter |
|---|---|---|---|---|---|---|---|---|
| seq1 | single marker, IPPE_SQUARE, raw | 100% (19) | 100% | 0.72 deg | 1.8 mm | 1.1 / 11.8 px | 5 | 3.15 px |
| seq1 | 2x2 board, raw | 100% (9) | 100% | 0.32 deg | 0.9 mm | 0.5 / 4.6 px | 6 | 3.04 px |
| seq1 | 2x2 board + 1-marker jump check | 100% (10) | 100% | 0.32 deg | 0.9 mm | 0.5 / 3.8 px | 1 | 2.31 px |
| seq1 | + One-Euro smoothing (default) | 100% (10) | 100% | 0.60 deg | 1.1 mm | 0.7 / 4.2 px | 0 | 1.10 px |
| seq2 | single marker, IPPE_SQUARE, raw | 99% (19) | 98% | 0.57 deg | 2.4 mm | 1.4 / 11.3 px | 3 | 3.24 px |
| seq2 | 2x2 board, raw | 100% (10) | 100% | 0.27 deg | 1.3 mm | 0.8 / 5.5 px | 0 | 2.24 px |
| seq2 | 2x2 board + 1-marker jump check | 100% (11) | 100% | 0.27 deg | 1.3 mm | 0.8 / 6.1 px | 0 | 2.18 px |
| seq2 | + One-Euro smoothing (default) | 100% (11) | 100% | 0.57 deg | 0.7 mm | 0.9 / 5.3 px | 0 | 1.41 px |
