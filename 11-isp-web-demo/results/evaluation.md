# ISP evaluation

7 photos (OpenCV samples + 1 OpenCV stitching photo), each unprocessed into a 14-bit RGGB raw
with a random illuminant and realistic shot + read noise. Ground truth = what a perfect pipeline
outputs from the same sensor data (full colour at every pixel, no noise).

## 1. Demosaicing

| Method | Clean sensor: PSNR after demosaicing | Normal noise: PSNR after demosaicing | Normal noise: PSNR final sRGB | SSIM final |
|---|---|---|---|---|
| nearest | 32.23 dB | 30.94 dB | 22.83 dB | 0.5550 |
| bilinear (Lab 9) | 36.12 dB | 34.34 dB | 26.22 dB | 0.6813 |
| Malvar-He-Cutler | 37.42 dB | 33.81 dB | 24.58 dB | 0.6736 |
| OpenCV edge-aware | 36.82 dB | 34.07 dB | 25.48 dB | 0.6297 |
| OpenCV VNG (8-bit) | 40.16 dB | 34.90 dB | 25.84 dB | 0.6961 |

Per photo, clean sensor, PSNR after demosaicing (camera RGB):

| Photo | nearest | bilinear (Lab 9) | Malvar-He-Cutler | OpenCV edge-aware | OpenCV VNG (8-bit) |
|---|---|---|---|---|---|
| baboon.jpg | 25.4 | 27.7 | 30.1 | 28.0 | 30.2 |
| boat3.jpg | 37.3 | 40.2 | 42.6 | 41.0 | 43.9 |
| building.jpg | 30.5 | 37.4 | 38.9 | 38.9 | 42.2 |
| fruits.jpg | 35.8 | 40.7 | 43.8 | 41.3 | 44.9 |
| home.jpg | 28.7 | 31.2 | 34.1 | 31.7 | 34.9 |
| orange.jpg | 37.4 | 40.0 | 39.6 | 39.2 | 42.3 |
| smarties.png | 30.5 | 35.7 | 32.8 | 37.6 | 42.8 |

## 2. Automatic white balance (35 photo x illuminant cases)

Angular error between the estimated and the true illuminant colour (lower is better; < 3 deg is hard to see).

| Method | Mean | Median | Worst |
|---|---|---|---|
| gray world | 5.84 deg | 3.15 deg | 15.71 deg |
| white patch (99th pct) | 6.24 deg | 4.72 deg | 17.43 deg |
| shades of gray (p=6) | 4.54 deg | 4.68 deg | 11.09 deg |
| none | 18.28 deg | 18.34 deg | 20.88 deg |

## 3. What each stage is worth (Malvar-He-Cutler, as-shot WB)

| Pipeline | PSNR final | SSIM final |
|---|---|---|
| full pipeline | 24.87 dB | 0.6812 |
| skip black-level subtraction | 24.80 dB | 0.6857 |
| skip white balance | 13.54 dB | 0.5781 |
| skip colour correction matrix | 22.79 dB | 0.7483 |
| skip sRGB gamma | 14.11 dB | 0.4695 |

## 4. Denoising (4x the normal sensor noise, e.g. a dark scene at high ISO)

| Non-local means strength h | PSNR final | SSIM final |
|---|---|---|
| off | 21.45 dB | 0.4833 |
| 3 | 21.84 dB | 0.5585 |
| 6 | 23.44 dB | 0.6556 |
| 10 | 25.20 dB | 0.7064 |
