# Junction Vehicle Counter & Classifier

Counts and classifies vehicles (car, motorcycle, bus, truck) leaving a signalised 4-way junction from
one fixed pole camera, and estimates each vehicle's speed. Classical detection and tracking (MOG2,
morphology, Hungarian matching) with a small CNN for vehicle type and a ground-plane homography for
the counting lines and speeds.

![demo](results/demo.gif)

## Result
On two held-out 3-minute junction clips (different camera pose, sun, traffic and vehicles from the
training clip):

| Clip | Counted / true | Count F1 (right exit, within 2.5 s) | Vehicle type correct | Speed error |
|---|---|---|---|---|
| Test clip 1 | 126 / 125 | 82.1 % | 90.3 % | 4.0 km/h |
| Test clip 2 | 125 / 127 | 84.9 % | 86.0 % | 5.0 km/h |

- **Totals are within 1–2 %** of the truth. Per-event accuracy is lower because missed and extra
  counts partly cancel out: a merged pair counted once, a split truck counted twice.
- The CNN classifies **90 / 86 %** of counted vehicles correctly, against 86 % for a size-only random
  forest on the same detections (test clip 1).
- Speeds come from the ground-plane position of each track, so they are in real km/h, not pixels.

Full table: [results/evaluation.md](results/evaluation.md).

![screenshot](results/screenshot.jpg)

## How it works
1. **Detection** (`counter.py`, `Detector`):
   - MOG2 background subtraction with a long memory (3,000 frames), so cars waiting at a red light
     are not "learned" as background within one light cycle
   - MOG2's shadow label (grey, 127) is thrown away, so cast shadows do not join neighbouring
     vehicles into one blob
   - opening (3×3) removes noise, closing (9×9) fills windscreens and roof gaps
   - only blobs inside the carriageway mask count
2. **Tracking:** constant-velocity prediction plus Hungarian assignment on centre distance, gated by
   the track's size. A track must be seen 4 times before it can be counted.
3. **Ground plane:** a homography from 4 road-marking corners (the stop-line corners, measured in
   metres) maps each track's ground point (the bottom-centre of its box) into metres.
4. **Counting:** one line across the outgoing lanes of each arm, defined in metres.
   - A track is counted once, when its ground point crosses a line **moving away** from the junction.
   - Lines sit on the exit lanes, where traffic flows freely. Queues at the stop lines never touch
     them.
   - Boxes cut by the frame edge are ignored, because their bottom edge is the image border, not
     the vehicle.
5. **Vehicle type:** every 3rd frame a 64×64 crop of the track goes through the CNN (classes:
   car, motorcycle, bus, truck). Log-probabilities are summed over up to 12 crops per track.
   - Trained from scratch on 8,688 detection crops from the training clip, labelled automatically by
     overlap with the ground truth.
   - Validated on vehicles it never saw (96.4 %).
   - Augmentation includes colour permutation, so paint colour (yellow buses) is not a shortcut.
6. **Speed:** ground-point displacement over the last second, in km/h.

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/16-junction-vehicle-counter
pip install -r requirements.txt
python simulate.py --out data/seed2 --seed 2          # a 3-minute test clip (~4 min to render)
python run.py --video data/seed2/junction.mp4 --calibration data/seed2/calibration.json \
              --roi data/seed2/roi.png --out results/annotated.mp4
```
`run.py` prints the tallies per exit and class and writes every counted vehicle to
`results/counts.csv` (time, exit, class, speed).

To reproduce the evaluation:
```bash
python simulate.py --out data/seed1 --seed 1          # training clip
python simulate.py --out data/seed3 --seed 3          # second test clip
python make_crops.py                                  # labelled crops from the training clip
python classifier.py                                  # trains models/vehicle_cnn.keras (~20 min on CPU)
python evaluate.py                                    # test clips, plus shadow / morphology ablations
python make_demo.py
```

**Your own camera:** mount it high and still. Then:
1. Tape-measure 4 road-marking corners and write them, with their pixel positions, into a
   `calibration.json`.
2. Add your counting lines (in the same metres).
3. Paint a `roi.png` (white = road).

`run.py`'s help text shows the format. If the traffic looks different from the training clip,
retrain the CNN on a few hundred crops from your own camera (`make_crops.py` shows how they are cut).

## Files
| File | What it does |
|---|---|
| `simulate.py` | renders a junction clip with exact ground truth (see Test data) |
| `counter.py` | detection, tracking, counting, speed, drawing |
| `make_crops.py`, `classifier.py` | crop set and vehicle-type CNN (plus the size-only baseline) |
| `run.py` | command-line counter for any video |
| `evaluate.py`, `make_demo.py` | evaluation and demo |
| `models/vehicle_cnn.keras` | trained classifier (2 MB) |

## Test data
I had no permitted footage of a real Cairo junction with every vehicle labelled, so `simulate.py`
renders one with exact ground truth:
- **Junction:** a 4-arm junction, 2 lanes each way, right-hand traffic, a four-phase traffic light
  with real queues.
- **Vehicles:** cars, motorcycles, buses and trucks as shaded 3-D bodies with cast shadows. They go
  straight or turn, follow the car in front, and bunch up.
- **Camera:** a 22 m pole on one corner, so far vehicles are small and near ones hide each other.
- **Image effects:** drifting cloud light, sensor noise, pole sway and video compression.
- **Ground truth:** every vehicle's class, which exit line it crossed and when, its image box in
  every frame and its true speed.

The training clip (seed 1) is used only for the classifier crops. The two test clips use different
camera poses, sun angles and random traffic.

## Limitations
- **Merging is the main error.** Vehicles that drive close together, or overlap from the camera's
  view, become one blob: counted once, often as "bus" or "truck". A long truck can also split into
  two. A learned detector (YOLO-style) would separate them. Background subtraction can't.
- A bus pulling away from a long queue is partly invisible to MOG2 at first: its flat side looks the
  same from frame to frame. Counting on the exit lanes avoids most of this.
- The renderer is simple: flat-shaded boxes, no headlights, rain or night. Real footage will need
  retuning and real crops for the CNN.
- No transfer learning: ImageNet weights could not be downloaded on the build machine. Swapping
  `build_cnn()` for a MobileNetV3 backbone is a small change and should help on real footage.
- Speeds assume the ground point lies on a flat road. Expect several km/h of error, more for tall
  vehicles whose box bottom moves as they turn.

## Lessons learned
- **Where you count matters more than how you detect.** My first counting lines sat inside the
  queues, and stopped cars merged into one blob and fed into the background. Moving the lines to the
  free-flowing exit lanes, and counting only outward motion, removed most false counts.
- **Check the camera geometry before tuning anything.** One exit line first sat partly outside the
  frame. Vehicles there had boxes cut by the image edge and were never counted, which no threshold
  could fix.
- **Long memory, plus shadow removal.** The defaults (history 500, shadows kept) learned waiting
  cars into the background and joined vehicles through their shadows.
- **Totals hide errors.** Totals within 1 % looked excellent. Matching each count to a real vehicle
  showed about 15 % of counts were wrong in ways that cancel out.
- **Label crops from your own detector, not from perfect boxes.** The classifier then learns from the
  same loose, merged and clipped boxes it will see at run time.
