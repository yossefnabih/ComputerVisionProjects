# Build-Your-Own ISP: Interactive Camera Pipeline Demo

What does a phone camera do between the sensor and the JPEG? This web app shows it. A photo is turned
back into a realistic **14-bit Bayer raw** ("unprocessed"), and then *you* develop it: black level,
demosaicing (5 algorithms), automatic white balance, colour correction, exposure, gamma and
denoising. Every stage is shown **and scored against ground truth**. It extends my CSE381 Lab 9
mini-ISP (black level + bilinear demosaic) into a full, measurable pipeline.

![demo](results/demo.gif)

![app](results/app_screenshot.png)

## Result
- **Demosaicing:** on a clean sensor, Malvar-He-Cutler beats Lab 9's bilinear by **+1.3 dB** on
  average and up to +3 dB on textures. OpenCV's VNG is best overall (+4.0 dB).
- **White balance:** the best automatic method, *shades of gray*, estimates the light colour within
  **4.5° on average** (worst case 11°), across 35 photo × illuminant combinations.
- **Stage ablation:** skipping white balance costs **11 dB**, and skipping gamma costs 11 dB.

| Demosaicing (7 photos) | Clean sensor | Normal noise | Final sRGB (normal noise) |
|---|---|---|---|
| nearest neighbour | 32.2 dB | 30.9 dB | 22.8 dB |
| bilinear (Lab 9) | 36.1 dB | 34.3 dB | **26.2 dB** |
| **Malvar-He-Cutler (implemented here)** | 37.4 dB | 33.8 dB | 24.6 dB |
| OpenCV edge-aware | 36.8 dB | 34.1 dB | 25.5 dB |
| OpenCV VNG (8-bit) | **40.2 dB** | **34.9 dB** | 25.8 dB |

| White balance | Mean | Median | Worst | | Stage skipped | Final PSNR |
|---|---|---|---|---|---|---|
| gray world | 5.8° | 3.2° | 15.7° | | none (full pipeline) | 24.9 dB |
| white patch (99th pct) | 6.2° | 4.7° | 17.4° | | black level | 24.8 dB |
| **shades of gray (p = 6)** | **4.5°** | 4.7° | **11.1°** | | white balance | 13.5 dB |
| no white balance | 18.3° | 18.3° | 20.9° | | sRGB gamma | 14.1 dB |

Full tables (per photo, colour matrix, denoising): [results/evaluation.md](results/evaluation.md).

![demosaic artefacts](results/demosaic_zoom.png)

## What the numbers say
- **Demosaicing is a trade-off between sharpness and noise.** On a clean sensor, Malvar-He-Cutler's
  correction (it borrows edge detail from the channel that *is* known at each pixel) clearly beats
  bilinear. With sensor noise it amplifies the noise too, and simple bilinear smoothing wins. It also
  loses on very saturated images (`smarties`), where the colour channels don't move together.
- **The rest of the pipeline magnifies demosaicing errors.** White-balance gains of about 2×, the
  colour matrix and gamma turn a 34 dB demosaic into a 25 dB final image. That's why phone ISPs
  denoise and demosaic jointly. Non-local-means denoising at high ISO improves the final image by
  3.8 dB.
- **Black level** barely matters here: 64 of 16,383 is 0.4 % of the range. It matters in dark scenes
  and in the shadows, where the offset is a large share of the signal.

## How it works
- **Unprocess** (Brooks et al., CVPR 2019): sRGB → linear → inverse colour matrix → divide by the
  illuminant's white-balance gains → RGGB mosaic → shot + read noise → 14-bit with black level 64 (as
  in Lab 9). The ground truth is what a perfect pipeline produces from the same sensor data.
- **Pipeline** (`isp.py`):
  1. black-level subtraction and normalisation
  2. demosaicing: nearest, bilinear (Lab 9's normalised convolution), Malvar-He-Cutler (its four 5×5
     filters implemented from the paper), or OpenCV EA/VNG
  3. white balance: as-shot, gray world, white patch, or shades of gray
  4. 3×3 colour correction matrix
  5. exposure, then the sRGB gamma curve
  6. non-local-means denoising
- **App** (`app.py`, Gradio): pick or upload a photo; choose the light colour, sensor noise and every
  ISP option; see each stage, a zoomed ground-truth-vs-yours crop and the live PSNR and
  white-balance error.

## How to run
```bash
git clone https://github.com/yossefnabih/ComputerVisionProjects
cd ComputerVisionProjects/11-isp-web-demo
pip install -r requirements.txt
python app.py              # open http://127.0.0.1:7860
python evaluate.py         # reproduces results/evaluation.md and the figures
```

**Put it online (optional, free):**
1. Create a new Space on huggingface.co (SDK: **Gradio**).
2. Upload `app.py`, `isp.py`, `requirements.txt` and the `samples/` folder.
3. The Space builds itself and gives you a public link to share.

## Data
The sample photos are from OpenCV's BSD-licensed `samples/data` folder (baboon, building, fruits,
home, orange, smarties), plus `boat3.jpg` from OpenCV's stitching test images.

## What I learned
Lab 9 treated demosaicing as the whole job. Building the rest of the pipeline showed that every
later stage multiplies its errors: white balance roughly doubles the red and blue channels, and the
colour matrix and gamma amplify noise further. Measuring each stage against ground truth also
overturned my expectation: the "better" Malvar-He-Cutler filter wins only on a clean sensor. With
real noise, the simplest filter came out ahead.

## Built with
Python · OpenCV · NumPy · scikit-image · Gradio — CSE381 Computer Vision, MSA University
