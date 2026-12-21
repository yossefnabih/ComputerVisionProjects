"""Score every ISP stage against ground truth (photos 'unprocessed' into raw, see isp.py).

Writes results/evaluation.md, results/demosaic_zoom.png (artefacts close up) and results/stages.png.
Usage:  python evaluate.py
"""
import glob
import os

import cv2
import numpy as np
from skimage.metrics import structural_similarity

import isp

IMAGES = sorted(glob.glob("samples/*.*"))


def ssim(a, b):
    return structural_similarity(np.clip(a, 0, 1), np.clip(b, 0, 1), channel_axis=2, data_range=1.0)


def main():
    rng = np.random.default_rng(381)
    lines = ["# ISP evaluation", "",
             f"{len(IMAGES)} photos (OpenCV samples + 1 OpenCV stitching photo), each unprocessed into a 14-bit RGGB raw",
             "with a random illuminant and realistic shot + read noise. Ground truth = what a perfect pipeline",
             "outputs from the same sensor data (full colour at every pixel, no noise).", ""]

    # ---------------------------------------------------------------- 1. demosaicing
    per = {d: [] for d in isp.DEMOSAIC}
    per_img = {}
    for f in IMAGES:
        img = cv2.imread(f)
        raw0, meta0, truth0 = isp.unprocess(img, rng, noise=0.0)     # clean sensor
        raw, meta, truth = isp.unprocess(img, rng, gains=np.array(meta0["wb_gains"]), noise=1.0)
        m0, m = isp.normalize(raw0), isp.normalize(raw)
        for d in isp.DEMOSAIC:
            st, _ = isp.process(raw, meta, demosaic=d)
            r = (isp.psnr(isp.DEMOSAIC[d](m0), truth0["camera_rgb"]), isp.psnr(isp.DEMOSAIC[d](m), truth["camera_rgb"]),
                 isp.psnr(st["5 final (sRGB)"], truth["srgb"]), ssim(st["5 final (sRGB)"], truth["srgb"]))
            per[d].append(r)
            per_img.setdefault(os.path.basename(f), {})[d] = r[0]
    lines += ["## 1. Demosaicing", "",
              "| Method | Clean sensor: PSNR after demosaicing | Normal noise: PSNR after demosaicing | "
              "Normal noise: PSNR final sRGB | SSIM final |", "|---|---|---|---|---|"]
    for d, v in per.items():
        v = np.array(v)
        lines.append(f"| {d} | {v[:, 0].mean():.2f} dB | {v[:, 1].mean():.2f} dB | {v[:, 2].mean():.2f} dB | {v[:, 3].mean():.4f} |")
    lines += ["", "Per photo, clean sensor, PSNR after demosaicing (camera RGB):", "",
              "| Photo | " + " | ".join(isp.DEMOSAIC) + " |", "|---|" + "---|" * len(isp.DEMOSAIC)]
    for f, v in per_img.items():
        lines.append(f"| {f} | " + " | ".join(f"{v[d]:.1f}" for d in isp.DEMOSAIC) + " |")

    # ---------------------------------------------------------------- 2. white balance
    errs = {w: [] for w in isp.WB_METHODS if w not in ("as-shot (metadata)",)}
    for f in IMAGES:
        img = cv2.imread(f)
        for _ in range(5):
            raw, meta, truth = isp.unprocess(img, rng, noise=1.0)
            cam = isp.demosaic_mhc(isp.normalize(raw))
            for w in errs:
                errs[w].append(isp.angular_error(isp.wb_estimate(cam, w, meta), meta["wb_gains"]))
    lines += ["", f"## 2. Automatic white balance ({len(IMAGES) * 5} photo x illuminant cases)", "",
              "Angular error between the estimated and the true illuminant colour (lower is better; < 3 deg is "
              "hard to see).", "", "| Method | Mean | Median | Worst |", "|---|---|---|---|"]
    for w, v in errs.items():
        lines.append(f"| {w} | {np.mean(v):.2f} deg | {np.median(v):.2f} deg | {np.max(v):.2f} deg |")

    # ---------------------------------------------------------------- 3. stage ablation
    abl = {"full pipeline": {}, "skip black-level subtraction": dict(black_level=False),
           "skip white balance": dict(wb="none"), "skip colour correction matrix": dict(use_ccm=False),
           "skip sRGB gamma": dict(gamma=False)}
    res = {k: [] for k in abl}
    for f in IMAGES:
        raw, meta, truth = isp.unprocess(cv2.imread(f), rng, noise=1.0)
        for k, kw in abl.items():
            st, _ = isp.process(raw, meta, **kw)
            res[k].append((isp.psnr(st["5 final (sRGB)"], truth["srgb"]), ssim(st["5 final (sRGB)"], truth["srgb"])))
    lines += ["", "## 3. What each stage is worth (Malvar-He-Cutler, as-shot WB)", "",
              "| Pipeline | PSNR final | SSIM final |", "|---|---|---|"]
    for k, v in res.items():
        v = np.array(v)
        lines.append(f"| {k} | {v[:, 0].mean():.2f} dB | {v[:, 1].mean():.4f} |")

    # ---------------------------------------------------------------- 4. denoising at high noise
    dn = {0: [], 3: [], 6: [], 10: []}
    for f in IMAGES:
        raw, meta, truth = isp.unprocess(cv2.imread(f), rng, noise=4.0)
        for h in dn:
            st, _ = isp.process(raw, meta, denoise=h)
            dn[h].append((isp.psnr(st["5 final (sRGB)"], truth["srgb"]), ssim(st["5 final (sRGB)"], truth["srgb"])))
    lines += ["", "## 4. Denoising (4x the normal sensor noise, e.g. a dark scene at high ISO)", "",
              "| Non-local means strength h | PSNR final | SSIM final |", "|---|---|---|"]
    for h, v in dn.items():
        v = np.array(v)
        lines.append(f"| {'off' if h == 0 else h} | {v[:, 0].mean():.2f} dB | {v[:, 1].mean():.4f} |")

    os.makedirs("results", exist_ok=True)
    open("results/evaluation.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    figures(rng)


def label(img, text):
    out = isp.to_bgr8(img).copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (25, 25, 25), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def figures(rng):
    # demosaic artefacts, zoomed (nearest-neighbour upscaling so the pixels stay visible)
    rows = []
    for f, (y, x) in (("samples/building.jpg", (140, 330)), ("samples/baboon.jpg", (300, 230))):
        raw, meta, truth = isp.unprocess(cv2.imread(f), rng, noise=1.0)
        tiles = [label(cv2.resize(truth["srgb"][y:y + 64, x:x + 64], (256, 256), interpolation=cv2.INTER_NEAREST), "ground truth")]
        for d in ("nearest", "bilinear (Lab 9)", "Malvar-He-Cutler", "OpenCV edge-aware"):
            st, _ = isp.process(raw, meta, demosaic=d)
            out = st["5 final (sRGB)"]
            p = isp.psnr(out, truth["srgb"])
            tiles.append(label(cv2.resize(out[y:y + 64, x:x + 64], (256, 256), interpolation=cv2.INTER_NEAREST),
                               f"{d.split(' (')[0]} {p:.1f} dB"))
        rows.append(np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in tiles]))
    cv2.imwrite("results/demosaic_zoom.png", np.vstack([np.pad(r, ((0, 6), (0, 0), (0, 0)), constant_values=255) for r in rows]))
    # every stage of one photo
    raw, meta, truth = isp.unprocess(cv2.imread("samples/fruits.jpg"), rng, noise=1.0)
    st, _ = isp.process(raw, meta)
    tiles = [label(cv2.resize(v, (300, round(300 * v.shape[0] / v.shape[1])), interpolation=cv2.INTER_AREA), k[2:])
             for k, v in st.items()]
    cv2.imwrite("results/stages.png", np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in tiles]))


if __name__ == "__main__":
    main()
