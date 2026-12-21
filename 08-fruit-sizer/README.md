# Fruit & Produce Sizer

Measures fruit **in millimetres from one phone photo**: length, width, volume and an estimated
weight. You put the fruit on a printed ArUco mat. It uses a calibrated phone camera and, instead of
measuring the fruit's footprint (which only works for flat objects such as coins), it fits a **3-D spheroid
to the silhouette rays**. That removes the error a flat measurement makes on round produce.

![demo](results/demo.gif)

## Result
Coloured produce (apples, oranges, tomatoes, limes, lemons) measured with **0.30 mm mean error
(0.46 %)**. The flat footprint method is off by **+12.5 mm (18.7 %)** on the same photos. 87 of 94 fruit
were measured, 5 were correctly flagged as "partly hidden / uncertain" instead of guessed, and 2 were
missed. The test set is 40 ray-traced photos made through my phone's real lens model, with exact
true sizes.

![measured](results/example_measured.jpg)

| Method (coloured produce, 79 fruit) | Mean abs error | 95th pct | Mean relative error |
|---|---|---|---|
| **Spheroid tangency fit (this project)** | **0.30 mm** | **0.65 mm** | **0.46 %** |
| Flat footprint method (outline projected onto the table) | 12.5 mm | 28.6 mm | 18.7 %, always too large |

| Fruit | Mean abs error (length / width) | | Camera tilt | Mean abs error |
|---|---|---|---|---|
| apple (16) | 0.29 / 0.29 mm | | 10–20° | 0.26 mm |
| orange (17) | 0.27 / 0.27 mm | | 20–30° | 0.34 mm |
| tomato (16) | 0.27 / 0.27 mm | | 30–45° | 0.31 mm |
| lime (22) | 0.30 / 0.30 mm | | | |
| lemon (8, elongated) | 0.50 / 0.40 mm | | | |

Full tables: [results/evaluation.md](results/evaluation.md).

## How it works
1. **Pose from the mat:**
   - `cv2.aruco` finds any of the 4 markers on the printed A4 mat
   - all visible marker corners go into `solvePnP` (IPPE, then LM refinement) with the phone's calibrated K
     and lens distortion
   - that gives the camera's position and angle relative to the table in mm
   - each marker works on its own, so fruit may cover part of the mat
2. **Segmentation:**
   - **colour:** fruit pixels are those clearly coloured in Lab (a*, b*); paper, markers and shadows
     are colourless
   - **watershed:** splits fruit that overlap in the image
   - **GrabCut:** refines every blob, seeded from that mask
3. **Silhouette → 3-D size (the key idea):**
   - every outline pixel defines a viewing ray (`undistortPoints`) that just grazes the fruit
   - the fruit is modelled as a spheroid **resting on the table**: centre height = half its width,
     long axis horizontal
   - `scipy.optimize.least_squares` finds position, direction, length and width so that every ray is
     tangent to the surface, measured as the ray's distance to the centre in the spheroid's unit-sphere
     space
   - a sphere is fitted too; the spheroid is kept only when the fruit is clearly elongated
4. **The flat footprint method** (the baseline) intersects the same rays with the table. That's exact for a
   coin, but for a 3-D fruit the top of the fruit projects far behind it, so the footprint is always
   too big.
5. **Knowing when not to answer:**
   - outline points touching another fruit or the mat's edge aren't the true silhouette, so they're
     dropped
   - if less than 60 % of the outline is left, the fruit is reported as *partly hidden – move it*
   - a fit that misses the rays by more than 1 mm is reported as *uncertain*
   - without these checks, a lemon half-hidden behind an orange "measured" 14 mm wide
6. **Output:** length, width, volume (4/3·π·a·b²) and weight (at about 0.95 g/cm³).

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/08-fruit-sizer
pip install -r requirements.txt
python measure.py --input examples                 # annotated images + fruit.csv in results/measured
python render.py --n 40 --out data/renders --seed 8 # the 40 test photos (~3 min)
python evaluate.py                                  # reproduces results/evaluation.md
```
**Real use:**
1. Print `mat/mat.pdf` at 100 %. Check the 100 mm scale bar with a ruler.
2. Put the fruit on the mat, a few cm apart, and keep at least one marker visible.
3. Take an **uncropped** photo with the calibrated phone and run `python measure.py --input photo.jpg`.

With another camera, calibrate it (any chessboard calibration) and pass `--calibration my_camera.json`.

## Test data
`render.py` ray-traces fruit on the mat through the **real lens model** (calibrated K + distortion):
- spheres for orange, apple, tomato and lime; elongated spheroids for lemon and egg
- procedural skins (dimples, streaks, a glossy tomato with its calyx), diffuse + specular shading,
  cast and contact shadows
- a wooden table, random camera tilt (10–45°), distance and direction, noise and JPEG compression

The exact size of every fruit is saved.

**Findings worth knowing:**
- **Calibration sensitivity:** ignoring the lens distortion or using a focal length 5 % off changed
  the error by under 0.05 mm here. The mat fixes the scale, and the fruit sit near the image centre
  where the distortion is small. The calibration matters more for objects near the image edges.
- **Pale produce on white paper is the weak spot.** Eggs: 8 of 12 measured, 21 % error, because the lit
  side of an egg is as white as the paper, so the silhouette gets cut short. A dark mat fixes this.

## Lessons learned
Footprint measurement works for a coin because a coin is flat. The same back-projection overestimates a
round fruit by about 19 %, because the outline you see belongs to the top of the fruit, not to the
table. Treating each outline pixel as a ray that *touches* the fruit, and fitting a 3-D shape to all
those rays, turned a 12 mm error into 0.3 mm. The other lesson was to refuse to answer: a half-hidden
fruit fits a wrong shape perfectly well, so the tool checks how much of the outline it can trust
before it reports a number.

## Built with
Python · OpenCV (ArUco, solvePnP, GrabCut, watershed) · NumPy · SciPy
