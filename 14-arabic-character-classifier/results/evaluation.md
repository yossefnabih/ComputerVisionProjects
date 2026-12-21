# Arabic handwritten character evaluation

AHCD: 13440 training images, 3360 test images. Test images come from **writers not in the training set**.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| kNN (k=3), raw pixels | 83.93% | 0.839 |
| SVM (RBF), HOG features | 93.15% | 0.932 |
| CNN (this repo, ~300k params) | 96.49% | 0.965 |
| _Published CNN (El-Sawy et al. 2017)_ | _94.9%_ | |

Most-confused letter pairs (CNN, both directions):

| Pair | Errors | Difference |
|---|---|---|
| ت / ث (teh / theh) | 16 | 2 vs 3 dots |
| د / ذ (dal / thal) | 12 | one dot |
| ذ / ز (thal / zain) | 11 | same dot, angle vs curve |
| ر / ز (reh / zain) | 9 | one dot |
| ح / خ (hah / khah) | 7 | one dot |
| ف / ق (feh / qaf) | 6 | 1 vs 2 dots, tail depth |

Confidence: 94.4% of test letters get confidence ≥ 0.90, and those are 98.49% correct; the remaining 5.6% are 62.8% correct (flag them for review).

## Word reader

200 word photos (40 everyday words, letters written separately), made from **test-writer** letters with paper texture, uneven light, tilt, blur, noise and JPEG compression.

| Metric | Result |
|---|---|
| Letter segmentation (right number of letters) | 98.0% |
| Character error rate (CER) | 5.8% |
| Words read exactly right | 83.0% |
