# Landmark & Campus Panorama Stitcher

Stitches **N overlapping photos, given in any order**, into one seamless panorama. It uses SIFT
features, a ratio test, RANSAC, automatic image ordering, cylindrical projection for wide views,
and **multi-band blending** implemented from scratch with Laplacian pyramids. This extends my
CSE381 Lab 7 stitcher, which joined exactly 2 photos with feather blending.

![demo](results/demo.gif)

## Result
6 photos → one **3312×685 px, ~180° panorama** · same result for **5/5 shuffled input orders** ·
RANSAC inlier ratio **80–86 %** · multi-band blending keeps **99–100 % of the sharpness**, where
feather blending keeps 81–90 %.

![boat panorama](results/boat_panorama.jpg)

| Blending (same alignment) | Seam visibility (1.00 = invisible) | Sharpness kept in overlaps |
|---|---|---|
| None (hard seams) | 2.11 / 1.37 | 100 % |
| Feather (Lab 7) | 1.15 / 1.26 | 90 % / 81 % |
| **Multi-band (this project)** | **1.13 / 1.20** | **99 % / 100 %** |

Values are boat / map. Full tables: [results/evaluation.md](results/evaluation.md).

![blending comparison](results/blending_comparison.jpg)

The map mosaic shows why blending matters. The paper is folded, so no homography aligns it
perfectly. Feather blending averages the two misaligned copies (ghosting); multi-band takes fine
detail from one photo only and still hides the seam.

## How it works
1. **Features + matching:** SIFT (up to 4,000 per photo), FLANN 2-NN matching, Lowe's ratio test (0.75).
2. **Geometry:** RANSAC homography (3 px) for every pair; pairs with fewer than 20 inliers are treated
   as not overlapping.
3. **Automatic ordering (stretch goal):** the pairs form a graph weighted by inlier count. The photo
   with the most inliers becomes the reference, and a maximum spanning tree chains every photo's
   transform to it. Input order doesn't matter, and 2-D grids (like the map) work too.
4. **Projection:** planar first. If the flat canvas blows up (a wide sweep, like the 180° river view),
   it switches automatically to a **cylindrical projection**:
   - the focal length is estimated from the homographies (Szeliski & Shum)
   - every photo is wrapped onto a cylinder
   - photos are aligned again with a similarity transform
5. **Seams:** each pixel belongs to the photo whose border is farthest away (distance transform). That
   puts every seam in the middle of an overlap.
6. **Multi-band blending (Burt & Adelson):**
   - each photo gets a Laplacian pyramid (5 levels), and its seam mask gets a Gaussian pyramid
   - the bands are mixed with those masks and the pyramid is collapsed
   - coarse bands blend over a wide area and fine bands over a couple of pixels, so there are no
     visible seams and no ghosting
7. **Crop** to a clean rectangle with no black wedges (`--crop`).

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/03-panorama-stitcher
pip install -r requirements.txt
python stitch.py --images "examples/boat/*.jpg" --out results/boat_panorama.jpg --crop
python stitch.py --images "examples/budapest/*.jpg" --out results/budapest_panorama.jpg --crop
python evaluate.py                                   # reproduces results/evaluation.md
```
Options: `--blend multiband|feather|none`, `--projection auto|planar|cylindrical`, `--ratio 0.75`, `--ransac 3.0`.

**Your own panorama:** stand in one spot and rotate the phone (don't walk), keep about 40 % overlap,
and lock the exposure if you can. Then run `python stitch.py --images "photos/*.jpg" --crop`.

## Data
The example sets are the stitching test images from OpenCV's test data
([opencv_extra](https://github.com/opencv/opencv_extra), `testdata/stitching`). They're resized to
1200 px on the long side.

## What I learned
Alignment was only half the problem. Lab 7's feather blending looked fine on two well-aligned photos,
but on a folded map it averaged two slightly different copies into a blurry ghost. Splitting the
image into frequency bands (the same Laplacian pyramids as Lab 3) fixed it: seams disappear in the
low frequencies, and the detail stays sharp because each fine-scale pixel comes from a single photo.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
