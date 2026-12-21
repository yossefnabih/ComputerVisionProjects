# Fruit sizer evaluation

40 ray-traced photos, 94 fruit, camera tilt 10-45 deg, distance 380-520 mm,
the phone's calibrated K + lens distortion. Errors over length AND width of every detected fruit.

- Fruit measured: **87/94** · flagged (partly hidden, or the fit does not explain the outline): **5** · missed: **2**

Headline errors are for coloured produce (apple, lemon, lime, orange, tomato); eggs are reported
separately because pale-on-white segmentation is the known weak spot.

| Method (coloured produce) | Mean abs error | 95th pct | Mean relative error |
|---|---|---|---|
| **Spheroid tangency fit (this project)** | **0.30 mm** | 0.65 mm | **0.46 %** |
| Flat footprint method (outline back-projected onto the table) | 12.5 mm | 28.6 mm | 18.7 % (always too large: mean +12.5 mm) |

Eggs (pale on white paper): 8/12 measured, 3 flagged, mean abs error 11.1 mm (21.0 %): the lit side of the egg is as white as the paper, so the silhouette is cut short.

| Fruit | n | Mean abs error (length / width) |
|---|---|---|
| apple | 16 | 0.29 / 0.29 mm |
| egg | 8 | 13.61 / 8.57 mm |
| lemon | 8 | 0.50 / 0.40 mm |
| lime | 22 | 0.30 / 0.30 mm |
| orange | 17 | 0.27 / 0.27 mm |
| tomato | 16 | 0.27 / 0.27 mm |

| Camera tilt from vertical | Mean abs error |
|---|---|
| 10-20 deg | 0.26 mm (n=26) |
| 20-30 deg | 0.34 mm (n=22) |
| 30-45 deg | 0.31 mm (n=31) |

## How sensitive is it to the calibration? (same photos, coloured produce)

| Calibration used | Mean abs error | Mean relative error |
|---|---|---|
| Calibrated K + distortion | 0.30 mm | 0.46 % |
| Calibrated K, distortion ignored | 0.26 mm | 0.40 % |
| focal length 5 % too long (no calibration), distortion ignored | 0.28 mm | 0.43 % |
