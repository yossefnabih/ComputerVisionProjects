# Arabic Handwritten Character Reader

Recognises the 28 handwritten Arabic letters and reads short words written letter by letter, as on
boxed forms (names, ID fields, exam sheets). A small CNN reaches **96.5 % on writers it never saw**,
ahead of the published 94.9 % on the same benchmark. A segmentation front-end turns a phone photo
of a word into text.

![demo](results/demo.gif)

## Result
**Characters** (AHCD: 60 writers; the 3,360 test images come from writers not in the training set):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| kNN (k=3) on raw pixels | 83.9 % | 0.839 |
| SVM (RBF) on HOG features | 93.2 % | 0.932 |
| **CNN (this repo, ~300k parameters)** | **96.5 %** | **0.965** |
| _Published CNN (El-Sawy, Loey & El-Bakry 2017)_ | _94.9 %_ | |

Confidence is meaningful: 94 % of letters come out at ≥ 0.90 confidence and those are **98.5 %**
correct. The other 6 % are only 63 % correct, so the reader marks them for review instead of
guessing silently.

**Words:** 200 photos of 40 everyday words, written with test-writer letters and photographed with
paper texture, uneven light, tilt, blur, noise and JPEG compression:

| Metric | Result |
|---|---|
| Letters found (right count) | 98.0 % |
| Character error rate | 5.8 % |
| Words read exactly right | 83.0 % |

![words](results/words.png)

Full numbers: [results/evaluation.md](results/evaluation.md).

## Where it goes wrong
Almost every remaining error is a **dot problem**. Many Arabic letters share one body and differ only
in their dots:

| Most-confused pair | Errors (of 3,360) | Only difference |
|---|---|---|
| ت / ث | 16 | 2 vs 3 dots |
| د / ذ | 12 | one dot |
| ذ / ز | 11 | same dot, angled vs curved body |
| ر / ز | 9 | one dot |
| ح / خ | 7 | one dot |
| ف / ق | 6 | 1 vs 2 dots, tail depth |

A dot is a few pixels at 32×32, and writers place, merge or skip dots freely. Two dots written as
one dash look like a single dot. Fixing this would take higher resolution or a separate dot counter,
not a bigger network.

![confusion](results/confusion.png)

## How it works
1. **Normalisation** (`chars.py`, used for training and at run time): threshold, crop to the ink's
   bounding box, scale the longest side to 22 px keeping the aspect ratio, and centre it in 32×32.
   AHCD letters are drawn at very different sizes and positions, so this matters most for the
   classical models:

   | | Original images | Normalised |
   |---|---|---|
   | kNN, raw pixels | 50.5 % | 83.9 % |
   | SVM, HOG | 80.8 % | 93.2 % |

2. **CNN** (`model.py`): 3 blocks of 2× (Conv–BatchNorm–ReLU), pooling and dropout, then Dense 256.
   - Augmentation: rotation ±10°, scale 0.9–1.1, shift ±2 px, thicker/thinner strokes.
   - **No flips.** A mirrored Arabic letter is a different letter or not a letter at all.
   - 30 epochs on a CPU; best validation checkpoint kept (97.1 %). The test writers are never touched
     during training.
3. **Word reader** (`reader.py`):
   - adaptive threshold
   - connected components; components that overlap horizontally belong to one letter, so dots and
     hamza join their letter's body
   - each letter goes through the same normalisation and the CNN
   - letters are read **right to left**

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/14-arabic-character-classifier
pip install -r requirements.txt
python read.py my_word_photo.jpg          # uses the included model
python read.py letter.jpg --chars         # a photo of one letter: top-3 guesses
```
To reproduce everything (the dataset downloads automatically from the authors' GitHub, ~40 MB):
```bash
python classical.py      # kNN / SVM baselines
python train.py          # CNN, ~35 min on 2 CPU cores
python make_words.py     # word photos from the test writers
python evaluate.py       # writes results/evaluation.md and the figures
python make_demo.py
```
For your own photos: write each letter separately in dark ink on light paper, with some space between
letters. Joined (cursive) handwriting is out of scope; see below.

## Files
| File | What it does |
|---|---|
| `chars.py` | alphabet, AHCD download and loading, the normalisation |
| `classical.py` | kNN and HOG + SVM baselines |
| `model.py`, `train.py` | the CNN and its training |
| `reader.py` | segmentation and right-to-left reading |
| `read.py` | command-line reader |
| `make_words.py` | builds the word-photo test set from test-writer letters |
| `evaluate.py`, `make_demo.py` | evaluation and figures |
| `models/ahcd_cnn.keras` | trained model (9.5 MB) |

## Limitations
- **Isolated letters only.** Real Arabic handwriting joins most letters, and each letter has up to 4
  shapes depending on its position. Reading connected script needs a sequence model (CNN + BiLSTM +
  CTC) trained on a word dataset such as KHATT or IFN/ENIT.
- The word photos are built from real handwritten letters, but the layout and the "photo" effects
  are simulated. Real forms add box borders, printed labels and touching letters.
- No hamza variants (إ، ؤ، ئ), taa marbuta (ة) or alef maqsura (ى): AHCD has 28 base classes.

## Lessons learned
- **Preprocessing beat model choice for the baselines.** Size/position normalisation added 33 points
  to kNN. The "same" data was mostly measuring how big people write.
- **The right augmentation depends on the script.** Horizontal flips, a default in most image
  pipelines, would teach the model that mirrored letters are valid.
- **Writer-disjoint testing is the honest number.** A random split leaves the same writer on both
  sides and scores higher, but that is not what happens when a new person fills in a form.
- **Confidence is a feature.** Flagging the 6 % of low-confidence letters catches over half of all
  errors, which matters more on a form than one more point of accuracy.

## Data and credits
AHCD: A. El-Sawy, M. Loey, H. El-Bakry, "Arabic Handwritten Characters Recognition using
Convolutional Neural Network", WSEAS Transactions on Computer Research, 2017
([dataset](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset)). The dataset is not
included in this repo; `chars.py` downloads it.
