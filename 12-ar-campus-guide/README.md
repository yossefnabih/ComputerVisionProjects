# AR Campus Guide

Point a phone at a printed campus sign and a **3-D information panel and direction arrow** appear,
anchored to the wall, and stay put as you walk around. It uses my phone's own lens calibration
(Lab 8), a 2×2 ArUco board, `solvePnP`, a One-Euro filter against jitter, and 3-D content projected
back into each frame. A hand can cover most of the sign without losing the overlay.

![demo](results/demo.gif)

## Result
Overlay drawn within **0.7–0.9 px (median) of its true position**, 95 % of frames within 4–5 px,
**0 pose flips**, and jitter cut by **37–64 %**. That's on two hand-held test videos with exact
ground-truth poses: ±35° sweeps, 380–720 mm, motion blur, and a hand covering the sign in 25 % of the
frames.

![frames](results/screenshot.jpg)

| Pose method (video 1 / video 2) | Overlay error, median / 95th pct | Pose flips (> 10°) | Jitter |
|---|---|---|---|
| Single marker (`SOLVEPNP_IPPE_SQUARE`) | 1.1 / 11.8 px · 1.4 / 11.3 px | 5 · 3 | 3.2 px · 3.2 px |
| 2×2 board (all visible corners, IPPE + LM) | 0.5 / 4.6 px · 0.8 / 5.5 px | 6 · 0 | 3.0 px · 2.2 px |
| + distrust jumpy 1-marker poses | 0.5 / 3.8 px · 0.8 / 6.1 px | 1 · 0 | 2.3 px · 2.2 px |
| **+ One-Euro smoothing (default)** | **0.7 / 4.2 px · 0.9 / 5.3 px** | **0 · 0** | **1.1 px · 1.4 px** |

Full table: [results/evaluation.md](results/evaluation.md). The smoothing settings were tuned on
video 1 and checked on video 2.

## How it works
1. **Calibration:** K and the lens distortion come from my Lab 8 phone calibration (RMS 0.775 px),
   scaled to the 720×960 video.
2. **Markers:** `cv2.aruco.ArucoDetector` (DICT_4X4_50, sub-pixel corner refinement) finds whichever of
   the 4 markers are visible.
3. **Pose:** all visible corners go into one `solvePnPGeneric` (IPPE, for planar points), refined with
   `solvePnPRefineLM`.
   - Any **one** marker is enough, so a hand can cover 3 of the 4.
   - With a single small marker the pose is fragile: two tilts explain one square almost equally well
     (the planar ambiguity), and blur or a half-covered corner make it worse. The tracker takes the
     IPPE solution closest to the previous pose. If a one-marker pose still jumps more than 5°, it
     holds the last good pose instead (up to 10 frames).
4. **Smoothing:** a One-Euro filter (Casiez et al., 2012) on translation and on rotation (as a
   quaternion). It smooths strongly when the phone is still and lightly when it moves fast. The
   tuning trades jitter against lag:

   | min cutoff / β | Median overlay error | Jitter |
   |---|---|---|
   | 1.0 / 0.02 (heavy) | 1.71 px | 1.11 px |
   | **3.0 / 0.05 (chosen)** | **0.74 px** | **1.55 px** |
   | 5.0 / 0.10 (light) | 0.42 px | 1.91 px |
   | no filter | 0.54 px | 3.04 px |

   (Grid on video 1, before the 1-marker jump check was added.)
5. **Overlay:** the 3-D content lives in the sign's coordinate frame (mm):
   - an information panel standing 60 mm off the wall on two posts, warped in with
     `warpPerspective` from its projected corners
   - an extruded 3-D arrow, drawn face by face from back to front with back faces skipped
   - `cv2.projectPoints` puts everything into the image through the lens model

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/12-ar-campus-guide
pip install -r requirements.txt
python render_sequence.py --out data/seq1 --seed 1      # rendered test videos (~2 min each)
python render_sequence.py --out data/seq2 --seed 2
python run_ar.py --video data/seq1/video.mp4 --out results/ar_out.mp4
python evaluate.py                                      # reproduces results/evaluation.md
```
**Real use:**
1. Print `poster/poster.pdf` at 100 %. The markers must measure 60 mm.
2. Stick it on a wall.
3. Run `python run_ar.py --video 0 --calibration my_camera.json` with your webcam's calibration
   (`K`, `dist` and `image_size`, as in `calibration.json`).

The included `calibration.json` is my phone's, so it matches my phone's photos and videos.

## Test data
`render_sequence.py` ray-casts the sign on a painted wall through the real lens model:
- a hand-held trajectory: sweeps, a changing distance, roll, and 0.3° / 2 mm hand tremor
- 3-sample motion blur, a hand sliding over the sign, sensor noise and JPEG compression

Every frame's exact camera pose is saved, which is what makes the errors above measurable.

## What I learned
A pose that is accurate on average can still look terrible: the raw board pose was within half a
pixel most of the time, yet it shook by 3 px from frame to frame, and one half-covered, blurred marker
was enough to tilt the panel by 12°. The fixes were in time, not in the geometry: trusting a lone
marker only if it agrees with the recent past, and an adaptive low-pass filter that smooths when
the phone is still but follows quickly when it moves.

## Built with
Python · OpenCV (ArUco, solvePnP) · NumPy — CSE381 Computer Vision, MSA University
