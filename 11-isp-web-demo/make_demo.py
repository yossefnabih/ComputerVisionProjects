"""Build results/demo.gif: the ISP stage by stage, then demosaicing methods compared up close."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import isp

W, BOX = 760, 560


def frame(img_rgb, caption, sub=""):
    s = min(W / img_rgb.shape[1], BOX / img_rgb.shape[0])
    interp = cv2.INTER_NEAREST if s > 1 else cv2.INTER_AREA
    im = cv2.resize(np.clip(img_rgb, 0, 1), (round(img_rgb.shape[1] * s), round(img_rgb.shape[0] * s)), interpolation=interp)
    canvas = np.full((BOX + 64, W, 3), 245, np.uint8)
    y0, x0 = 64 + (BOX - im.shape[0]) // 2, (W - im.shape[1]) // 2
    canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = (im * 255 + 0.5).astype(np.uint8)
    pil = Image.fromarray(canvas)
    d = ImageDraw.Draw(pil)
    try:
        f1, f2 = ImageFont.truetype("DejaVuSans-Bold.ttf", 22), ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((12, 6), caption, fill=(20, 20, 20), font=f1)
    d.text((12, 36), sub, fill=(70, 70, 70), font=f2)
    return pil


def main():
    rng = np.random.default_rng(3)
    raw, meta, truth = isp.unprocess(cv2.imread("samples/fruits.jpg"), rng, gains=np.array([2.3, 1, 1.5]), noise=0.5)
    st, g = isp.process(raw, meta, wb="shades of gray (p=6)")
    m = isp.normalize(raw)
    y, x, c = 180, 180, 120
    mos = np.repeat(m[..., None], 3, 2)
    st = dict(st)
    st["1 raw mosaic"] = np.clip(mos * 2.5, 0, 1)                    # brightened for display
    subs = {"1 raw mosaic": "14-bit RGGB Bayer data after black-level subtraction: one colour per pixel",
            "2 demosaiced (camera RGB)": "Malvar-He-Cutler fills in the 2 missing colours; the sensor sees the world green",
            "3 white balanced": f"shades-of-gray estimates the light colour ({isp.angular_error(g, meta['wb_gains']):.1f} deg error)",
            "4 colour corrected (linear sRGB)": "3x3 colour correction matrix: camera RGB -> sRGB primaries",
            "5 final (sRGB)": f"sRGB gamma: done. PSNR vs ground truth {isp.psnr(st['5 final (sRGB)'], truth['srgb']):.1f} dB"}
    frames = [frame(st[k], k[2:].capitalize(), subs[k]) for k in st]
    # Bayer pattern close-up
    zoom = cv2.resize(np.clip(mos[y:y + 24, x:x + 24] * 2.5, 0, 1), (240, 240), interpolation=cv2.INTER_NEAREST)
    col = np.zeros((24, 24, 3)); col[0::2, 0::2, 0] = m[y:y + 24:2, x:x + 24:2]
    col[0::2, 1::2, 1] = m[y:y + 24:2, x + 1:x + 24:2]; col[1::2, 0::2, 1] = m[y + 1:y + 24:2, x:x + 24:2]
    col[1::2, 1::2, 2] = m[y + 1:y + 24:2, x + 1:x + 24:2]
    zcol = cv2.resize(np.clip(col * 2.5, 0, 1), (240, 240), interpolation=cv2.INTER_NEAREST)
    frames.insert(1, frame(np.hstack([zoom, np.ones((240, 8, 3)), zcol, np.ones((240, 8, 3)),
                                      cv2.resize(truth["srgb"][y:y + 24, x:x + 24], (240, 240), interpolation=cv2.INTER_NEAREST)]),
                           "Bayer mosaic up close", "raw values (brightened) | as the colours they came from | what it should become"))
    # demosaic comparison on the building
    raw2, meta2, truth2 = isp.unprocess(cv2.imread("samples/building.jpg"), rng, noise=0.0)
    yy, xx, cc = 140, 330, 64
    gt = cv2.resize(truth2["srgb"][yy:yy + cc, xx:xx + cc], (360, 360), interpolation=cv2.INTER_NEAREST)
    for d in ("nearest", "bilinear (Lab 9)", "Malvar-He-Cutler", "OpenCV VNG (8-bit)"):
        s2, _ = isp.process(raw2, meta2, demosaic=d)
        out = s2["5 final (sRGB)"]
        z = cv2.resize(out[yy:yy + cc, xx:xx + cc], (360, 360), interpolation=cv2.INTER_NEAREST)
        frames.append(frame(np.hstack([gt, np.ones((360, 8, 3)), z]), f"Demosaicing: {d}",
                            f"ground truth (left) vs result (right), clean sensor: {isp.psnr(out, truth2['srgb']):.1f} dB"))
    durations = [2200] * len(frames)
    norm = [f.quantize(colors=192, method=Image.Quantize.MEDIANCUT) for f in frames]
    norm[0].save("results/demo.gif", save_all=True, append_images=norm[1:], duration=durations, loop=0)
    print("wrote results/demo.gif", len(norm), "frames")


if __name__ == "__main__":
    main()
