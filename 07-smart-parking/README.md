# Smart Parking Occupancy Detector

A fixed camera watches a parking lot and reports **which bays are free, live**. The textbook approach,
MOG2 background subtraction, has a well-known flaw that this project measures: a car that stays
parked melts into the "background" and is reported as a free bay. The detector here uses a
lighting-invariant **edge-energy** feature per bay, an automatic threshold and a short persistence
check. It ignores cloud shadows, the evening fade and pedestrians.

![demo](results/demo.gif)

*Left: this detector. Right: MOG2 only. Red = occupied, green = free.*

## Result
On a **held-out clip** (24 bays, 4 minutes, 94 cars arriving or leaving), the detector is right for
**99.3 % of bay-frames, with 0 false and 0 missed changes** and a 0.3 s median delay. MOG2 background
subtraction alone gets **42 %** (78 false changes), because parked cars fade into its background model.

![free bays over time](results/free_bays.png)

| Detector (ranges over the clips; the held-out clip was run for MOG2 and the default only) | Accuracy | False changes per clip | Missed changes | Median delay |
|---|---|---|---|---|
| MOG2 only (background subtraction) | 39.5–43.4 % | 73–87 | 13–24 of ~93 | 0.2–0.4 s |
| Edge energy, every frame on its own | 99.1–99.4 % | 0–2 | 0–1 | ≈ 0 s |
| **Edge + hysteresis + 3-frame persistence (default)** | **99.1–99.3 %** | **0** | **0–1** | **0.3 s** |
| Edge + 12-frame persistence | 97.9–98.2 % | 0 | 0–1 | 1.2–1.5 s |
| Default + MOG2 motion gate | 98.6–99.3 % | 0 | 0–2 | 0.3 s |

Full tables: [results/evaluation.md](results/evaluation.md).

## How it works
1. **Bays:** each bay is a polygon, drawn once per camera with `draw_bays.py`. It is shrunk by 7 px so
   the painted lines don't count.
2. **Edge energy:** E = the mean gradient magnitude of **log(brightness)** inside the bay, after a
   small blur.
   - A car has windows, an outline and a roof edge; empty asphalt is smooth.
   - The log is the key: lighting multiplies brightness by a factor, the log turns that into an
     added constant, and the gradient removes it. Cloud shadows and the day-to-evening fade therefore
     don't change E.
3. **Automatic threshold:** Otsu's method on E over the first 5 s. Empty and occupied bays form two
   clusters, so no labelled data is needed.
4. **Hysteresis + persistence:** a bay turns occupied above T·1.12 and free below T·0.88, and only
   after the new state has held for 3 frames (0.3 s). This removes the flicker while a car manoeuvres.
5. **MOG2 (`createBackgroundSubtractorMOG2`)** is used twice:
   - as the baseline (bay occupied if more than 30 % of it is foreground)
   - as an optional *motion gate* (`--motion-gate`): a bay may only change state after something
     moved in it

**Honest finding:** the gate made no measurable difference on these clips. The log-gradient feature
already ignores the lighting changes the gate was meant to block, and longer persistence only added
delay. So both are off by default.

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/07-smart-parking
pip install -r requirements.txt
python simulate.py --out data/seed4 --seed 4        # 4-min test clip + ground truth (~3 min to render)
python run.py --video data/seed4/lot.mp4 --bays data/seed4/bays.json --out results/run
python evaluate.py --data data/seed1 data/seed2 data/seed3   # (render those seeds first)
```
**Your own camera:**
1. `python draw_bays.py --video my_lot.mp4 --out my_bays.json` (click 4 corners per bay)
2. `python run.py --video my_lot.mp4 --bays my_bays.json`

This writes an annotated video and `occupancy.csv` with one row per second (free count + every bay).

## Test data
`simulate.py` renders a top-down lot with exact ground truth for every bay in every frame:
- 24 bays; cars drive along the aisle, turn in, park for 25–110 s and leave
- hard cases: dark-grey and black cars on grey asphalt, white cars, oil stains in empty bays,
  pedestrians crossing the rows
- conditions: drifting cloud shadows, a day-to-evening fade (55 % darker, warmer, noisier), and
  sensor noise

Clips 1–3 were used during development; clip 4 was rendered after the settings were fixed. A real
lot adds challenges the simulator doesn't have, such as perspective, occlusion by neighbouring cars
and rain, so real footage is the next validation step.

## What I learned
Background subtraction answers "what changed?", not "what is there?". That's why it lost track of
every car that stayed long enough: 42 % accuracy. Choosing a feature that is invariant to lighting
by construction (gradients of the log image) did more than all the temporal tricks combined. The
held-out clip and the one-to-one change matching kept me honest: an earlier, looser metric had hidden
flicker as "missed" changes.

## Built with
Python · OpenCV (MOG2, Canny/Sobel, contours) · NumPy · Matplotlib — CSE381 Computer Vision, MSA University
