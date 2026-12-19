# Automatic Document & ID Scanner

Turns a phone photo of a page or ID card, taken at an angle and in uneven light, into a flat,
clean scan, the way CamScanner does. It finds the 4 page corners with no clicks, flattens the
page with a homography, removes the shading, and can batch a whole folder into one **searchable PDF**.

![demo](results/demo.gif)

## Result
Corners found in **29/30 test photos (97 %)** with a **median error of 1.3 px**. OCR character accuracy
goes from **14.8 % on the raw photo to 91.5 % on the scan**.

The test set is 30 synthetic phone photos where the true corners and text are known exactly
(details below). On 230 photos from 6 random seeds, **every A4 page** was found, and 222/230 (96.5 %) overall.

**Real photo:** a real university ID card, photographed on a busy red-and-black patterned cloth.
The card has rounded corners, so its outline never forms a clean 4-cornered shape. The Hough fallback
intersected the 4 edge lines and found the card anyway. On the raw photo Tesseract read the card
upside down and returned nonsense; on the scan it read **every line correctly**. Personal fields are
blurred in the committed copy (`examples/real_id.jpg`), and the scanner still finds the card on it.

![real ID: detection -> flat -> clean](results/real_id_steps.jpg)

| Strategy (ablation) | Detection success |
|---|---|
| Contours only | 17/30 (57 %) |
| Hough-line intersections only | 25/30 (83 %) |
| **Full pipeline (both, scored by side contrast)** | **29/30 (97 %)** |

## How it works
1. **Edges without text.** The photo is resized to 800 px. A 9×9 morphological closing wipes out the
   text, so only the page outline is left. Then Canny runs on three channels (gray, 1−saturation,
   Lab lightness), each with automatic and low thresholds. The low thresholds are for light desks.
2. **Two corner strategies.**
   - *Contours:* convex hull, then `approxPolyDP` down to 4 points. The quad must also pass checks:
     convex, large enough, no extreme angles.
   - *Hough lines (stretch goal):* `HoughLines`, split into 2 direction families with k-means on 2θ.
     The strongest line on each side is refit to its edge pixels with `fitLine`, and the 4
     intersections are the corners. This still works when part of the outline is broken.
3. **Picking the right quad.** Every candidate gets a score: the Lab colour difference between just
   inside and just outside each side, keeping the *weakest* side. A real page differs from the desk on
   all 4 sides, but wood-grain quads don't. Among the candidates that pass, the outermost one wins.
   Without that rule, an ID card's header band gets picked instead of the whole card.
4. **Refine + flatten.** `cornerSubPix` sharpens the corners at full resolution. `getPerspectiveTransform`
   and `warpPerspective` then map the page to a rectangle (optionally forced to A4, Letter or ID-card shape).
5. **Clean.** Dividing by a smooth estimate of the paper brightness removes the shadows. Then:
   - `bw`: adaptive Gaussian threshold AND a global Otsu threshold (the scan look; Otsu keeps large bold text solid)
   - `gray`: shading-free grayscale (best for OCR)
   - `color`: white balance + CLAHE (keeps logos and photos on ID cards)
6. **PDF.** Tesseract adds an invisible text layer, so you can search and copy the PDF's text.

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/01-document-scanner
pip install -r requirements.txt
python scan.py --input examples/page_00.jpg --debug          # -> results/page_00_scan.png + step sheet
python scan.py --input photos/ --paper a4 --pdf results/notes.pdf   # whole folder -> one PDF
python evaluate.py --ocr                                     # reproduce the numbers above
```
Options: `--mode bw|gray|color`, `--paper a4|letter|id`, `--manual` (click the corners if detection fails).
For searchable PDFs, install [Tesseract](https://github.com/tesseract-ocr/tesseract) (on Windows, the UB-Mannheim installer).

## Test data
`make_samples.py` renders A4 pages and ID cards and places each one on a desk (wood grain, dark cloth,
or a *light* desk that has low contrast with the paper). It adds a random perspective, a lighting
gradient, a soft shadow, blur, sensor noise and JPEG compression, then saves the true corners and text.
It uses a fixed seed, so `evaluate.py` regenerates the same 30 photos. Real photos go in `photos/`.

**Known failure case:** an ID card whose coloured header is almost the same colour as the desk
(a green or brown header on wood). That side of the card has no visible edge, so the detector
returns the card without its header. Use `--manual`, or put the card on a contrasting surface.

## What I learned
The hardest part was not the homography but choosing *which* four-sided shape is the page: the biggest
shape was often wood grain, and the strongest one was often an ID card's header band. Scoring every
candidate by its contrast against the desk on all four sides fixed both. Building my own test set with known
corners turned "it looks right" into a number (97 %), and that made every improvement easy to measure.

## Built with
Python · OpenCV · NumPy · Tesseract — CSE381 Computer Vision, MSA University
