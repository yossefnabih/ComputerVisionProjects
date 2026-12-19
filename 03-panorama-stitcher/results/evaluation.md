# Panorama stitcher evaluation

| Set | Photos | Projection (auto) | Shuffled inputs -> same panorama | RANSAC inlier ratio | Overlap grey-level difference (median, 0-255) |
|---|---|---|---|---|---|
| boat | 6 | cylindrical | 5/5 | 79.7% | 9.0 |
| budapest | 6 | planar | 5/5 | 86.0% | 13.5 |

## Blending (same alignment)

Seam visibility: edge strength on the seams / near the seams (1.00 = invisible seam). Sharpness: high-frequency energy in the overlaps relative to no blending.

| Set | Blending | Seam visibility | Sharpness kept |
|---|---|---|---|
| boat | multiband | 1.13 | 99% |
| boat | feather | 1.15 | 90% |
| boat | none | 2.11 | 100% |
| budapest | multiband | 1.20 | 100% |
| budapest | feather | 1.26 | 81% |
| budapest | none | 1.37 | 100% |
