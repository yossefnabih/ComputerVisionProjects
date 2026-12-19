# Ring-Road Lane Detector + Lane-Departure Warning

A classical, explainable lane detector for dashcam video. Every decision is a threshold or a
line fit that a regulator could audit line by line, unlike a black-box CNN. It finds both lane
lines, smooths them across frames, measures how far the car is from the lane centre in metres,
and raises a **lane-departure warning**. It's tested in daylight, on a curve with shadows and bright
concrete, and at (simulated) night.

![demo](results/demo.gif)

## Result
**110/110 hand-checked frames correct** (day + night) · departure warning **F1 92–94 %** against ground
truth · lateral-offset error **≈ 5 cm** (mean).

![hard cases](results/screenshot.jpg)

| Test | Result |
|---|---|
| Hand check, every 10th frame (3 clips, day + simulated night) | 110 / 110 correct |
| Departure warning vs ground truth (3 clips, 1,150 frames) | precision 92.5–95.3 %, recall 89.2–96.1 % |
| Offset error vs ground truth | mean 0.049–0.054 m, 95th pct < 0.10 m |
| Night, hard clip: both lines found per frame **with** vs **without** the adaptive colour mask | 100 % vs 86.1 % |
| Frame-to-frame jitter on the hard clip **with** vs **without** temporal smoothing | 2.2 vs 8.0 px |

Full tables: [results/evaluation.md](results/evaluation.md).

## How it works
Per frame (`lanes.py`):
1. **Paint mask:** keep white and yellow paint in HLS space. The thresholds *adapt* to the road's
   brightness inside the region of interest, so the same code works by day and at night.
2. **Edges:** Gaussian blur, then Canny on the paint mask.
3. **Region of interest:** a trapezoid covering the road ahead; everything else is ignored.
4. **HoughLinesP** finds line segments. Near-horizontal segments (shadows, car edges) are dropped by
   a slope limit.
5. **Left/right split by slope:** a negative slope on the left half is the left lane, a positive slope
   on the right half is the right lane. Each side gets a length-weighted least-squares fit of
   `x = m·y + b` (x as a function of y, so steep lines are not a problem).

Across frames (`LaneTracker`):

6. **Sanity checks + smoothing:** a new line that jumps more than 8 % of the image width is rejected.
   The lane width must stay plausible. Lines are exponentially smoothed (α = 0.25), and the last good
   line is held for up to 8 frames when the paint disappears.
7. **Lane-departure warning (stretch goal):** offset = (image centre − lane centre) × 3.7 m ÷ lane width
   in px, using the standard 3.7 m lane. Above 0.5 m, the lane turns red and shows **LANE DEPARTURE!**

## How the accuracy was measured
There are no hand labels, so I used two checks that need none:
- **Hand check:** `contact_sheet.py` draws every 10th frame with the detected lane, and I checked each
  one by eye (`results/handcheck_challenge_night.jpg` is one of the sheets).
- **Ground truth by construction:** `--simulate-drift` shifts each frame sideways by a *known* number of
  pixels, like a car drifting across its lane. That shift changes the true offset by exactly
  `shift × 3.7 / lane width`. Comparing the measured offset and the warning with that truth gives real
  error, precision and recall numbers.

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/02-lane-detector
pip install -r requirements.txt
python get_videos.py                     # downloads the 3 public test clips (~25 MB) into videos/
python detect.py --input videos/challenge.mp4 --out results/challenge_out.mp4
python detect.py --input videos/challenge.mp4 --out results/night_out.mp4 --night
python detect.py --input videos/solidYellowLeft.mp4 --out results/drift_out.mp4 --simulate-drift
python evaluate.py                        # reproduces results/evaluation.md
```
Your own dashcam clip works the same way: `python detect.py --input my_ringroad_clip.mp4 --out out.mp4`.
If your camera is mounted differently, adjust the `roi` trapezoid in `lanes.Params`.

## Data
The test clips are the public highway clips from Udacity's
[CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT licence). They aren't
committed; `get_videos.py` downloads them. The night condition is simulated: gamma darkening,
headlight-style falloff and sensor noise.

**Limitations:** each side is a straight line, so on sharp curves it follows the near part of the
marking and cuts the bend further ahead. A 2nd-order fit or a bird's-eye warp would fix that. The
3.7 m lane width is an assumption; Cairo's Ring Road lanes are narrower in places, which scales the
offset proportionally.

## What I learned
The per-frame detector was the easy part. Most of the robustness came from *time*: rejecting jumps,
smoothing and holding the last good line cut the jitter on the hard clip from 8 to 2 px. Simulating a
drift with a known shift gave me ground truth for free, which turned "the warning looks right" into
a measured F1 score.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
