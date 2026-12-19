# Evaluation on synthetic samples

- Samples: **30** (23 A4 pages, 7 ID cards), 1600x1200 px photos
- Detection success (all 4 corners within 1 % of the diagonal = 20 px): **29/30 (97%)**
- Corner error: median **1.26 px**, mean 5.33 px, max 116.39 px
- Strategy used: contours 30

| Background | Success |
|---|---|
| dark | 7/7 |
| light | 5/5 |
| wood | 17/18 |

**Ablation (single strategy, no fallback)**

| Strategy | Success |
|---|---|
| contours only | 17/30 (57%) |
| hough only | 25/30 (83%) |
| full pipeline | 29/30 (97%) |
