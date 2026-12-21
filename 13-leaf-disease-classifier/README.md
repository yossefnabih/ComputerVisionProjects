# Tomato Leaf Disease Classifier

Diagnoses 6 tomato-leaf conditions (healthy, bacterial spot, early blight, late blight, leaf mold,
septoria leaf spot) from a photo and shows **where the model looked** with Grad-CAM. Built to work
on leaves photographed in the field, not only on the plain lab backgrounds of the training data.

![demo](results/demo.gif)

## Result
Models trained on PlantVillage lab photos often score 97 % on lab photos and fall apart on real
backgrounds. To measure this, the same 1,405 test leaves are pasted onto **cluttered backgrounds
never used in training** (soil, mulch, grass, concrete, foliage), with uneven light and blur:

| Model | Lab test accuracy | Field test accuracy | Field macro-F1 |
|---|---|---|---|
| kNN on colour + texture features | 95.4 % | 19.1 % | 0.11 |
| SVM on colour + texture features | 97.4 % | 20.4 % | 0.07 |
| CNN, standard augmentation | **97.4 %** | 26.9 % | 0.17 |
| **CNN + background-swap augmentation** | 95.3 % | **79.2 %** | **0.78** |

(6 classes, so guessing gives 17 %.)

- **Every model that only saw lab photos falls to near chance.** The 97 % was mostly learned from
  the background and lighting of each class's photo sessions, not from the disease.
- **Background-swap training lifts field accuracy from 27 % to 79 %** and costs 2 points on lab
  photos. During training, 60 % of the leaves are cut out with their mask and pasted onto random
  field textures. The field test uses different texture palettes, so it measures generalisation,
  not memory.

Grad-CAM shows the difference. The standard model looks at the background, the background-swap model
at the lesions:

![grad-cam](results/gradcam.png)

Per class (field test, background-swap model): healthy 0.85, bacterial spot 0.87, leaf mold 0.81,
late blight 0.76, septoria 0.73, early blight 0.68 F1. Early blight and septoria are confused most:
both are small brown spots with rings. Full numbers: [results/evaluation.md](results/evaluation.md).

![confusion](results/confusion.png)

## How it works
1. **Data** (`prepare_data.py`):
   - 6 tomato classes of PlantVillage (9,350 images), resized to 128×128
   - stratified 70 / 15 / 15 split (train 6,542 / val 1,403 / test 1,405)
   - a leaf mask per image (saturation + Otsu threshold, largest component, holes filled) for compositing
2. **Field backgrounds** (`backgrounds.py`): procedural soil, dry grass, mulch, concrete and foliage
   textures with clutter (stones, other leaves, twigs). The leaf is scaled, rotated (±30°) and
   shifted, and gets a soft drop shadow, a lighting gradient, a colour cast, blur and noise.
   Training and test use different palettes and random streams.
3. **Classical baseline** (`classical.py`): hue-saturation histograms, colour moments and LBP texture
   with kNN and an RBF-SVM.
4. **CNN** (`cnn.py`, `train.py`):
   - about 49k parameters (separable convolutions, BatchNorm), 96×96 input, trained from scratch on
     CPU (~30 min)
   - standard augmentation: horizontal and vertical flips, brightness, contrast
   - `--bgswap` adds the background swap, with a fresh copy every epoch
   - model selection on validation lab photos + composites made with the training palettes
5. **Grad-CAM** (`evaluate.py`): the gradient-weighted activation map of the last convolution layer
   (Selvaraju et al., 2017), overlaid on the photo.

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/13-leaf-disease-classifier
pip install -r requirements.txt
python predict.py my_leaf.jpg               # top-3 diagnosis + Grad-CAM image in results/predictions/
```
To reproduce everything:
```bash
python prepare_data.py                      # sparse git clone of 6 classes (~165 MB), builds data/dataset.npz
python train.py --name cnn_plain
python train.py --name cnn_bgswap --bgswap
python evaluate.py                          # results/evaluation.md, confusion.png, gradcam.png
python make_demo.py
```
For your own photos: one leaf filling most of the frame, in daylight. `predict.py` takes the centre
square of the photo.

## Files
| File | What it does |
|---|---|
| `prepare_data.py` | download, resize, split and leaf masks |
| `backgrounds.py` | field textures and compositing (training and test streams) |
| `classical.py` | colour/texture features with kNN and SVM |
| `cnn.py`, `train.py` | the CNN, augmentation, background swap and training |
| `evaluate.py` | lab and field tests, per-class F1, confusion matrix, Grad-CAM |
| `predict.py` | command-line diagnosis with Grad-CAM |
| `models/` | both trained models (0.7 MB each) |

## Limitations
- **The field test is still simulated.** The leaves are real; the backgrounds are pasted on.
  Real photos add other leaves overlapping, dew, motion blur and partly shaded lesions. Collecting
  100 labelled phone photos per class would be the honest next test.
- 6 of PlantVillage's 10 tomato classes, to keep training on a CPU practical. The pipeline takes the
  others unchanged.
- No transfer learning in the reported numbers: ImageNet weights could not be downloaded on the build
  machine. `train.py --model mobilenetv2` is ready for it and would likely add several points.
- A classifier is not a diagnosis. A wrong "healthy" on a diseased plant is the costly error; it
  should be a screening tool with a confidence threshold, not a final answer.

## Lessons learned
- **A high test score can measure the dataset, not the task.** Every model, classical or CNN, scored
  95–97 % on lab photos and 19–27 % once the background changed.
- **Look at what the model looks at.** Grad-CAM showed the problem before the numbers did: heat on
  the background, not on the leaf.
- **Fix it in the data first.** Pasting leaves onto new backgrounds did far more than any change to
  the network. A mask per image was all it took.
- **Keep the test truly unseen.** Validating on composites from the training palettes overestimated
  field accuracy (91 % vs 79 %). The separate test palettes caught it.

## Data and credits
PlantVillage: D. P. Hughes and M. Salathé, "An open access repository of images on plant health to
enable the development of mobile disease diagnostics", 2015; S. P. Mohanty, D. P. Hughes and
M. Salathé, "Using Deep Learning for Image-Based Plant Disease Detection", Frontiers in Plant Science,
2016. Images from [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset),
CC BY-SA 3.0. Not included in this repo; `prepare_data.py` downloads them.
