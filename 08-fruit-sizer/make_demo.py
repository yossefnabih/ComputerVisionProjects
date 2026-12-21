"""Build results/demo.gif and results/example_measured.jpg from a few test photos."""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sizer

N_PICK = 3


def caption(img, text, sub, box=None):
    if box is not None:
        x0, y0, x1, y1 = box
        img = img[y0:y1, x0:x1]
    h, w = img.shape[:2]
    s = 560 / h
    im = cv2.resize(img, (round(w * s), 560), interpolation=cv2.INTER_AREA)
    canvas = np.full((560 + 70, im.shape[1], 3), 245, np.uint8)
    canvas[70:] = im
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    try:
        f1, f2 = ImageFont.truetype("DejaVuSans-Bold.ttf", 19), ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((10, 8), text, fill=(20, 20, 20), font=f1)
    d.text((10, 38), sub, fill=(70, 70, 70), font=f2)
    return pil


def flat_view(img, pose, fruits, K, dist):
    """What Lab 8's flat method measures: the outline projected onto the table (footprint)."""
    out = img.copy()
    for f in fruits:
        if f["model"] == "partly hidden":
            continue
        cnts, _ = cv2.findContours(f["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        n = cv2.undistortPoints(c.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        d = np.c_[n, np.ones(len(n))] @ pose["R"]
        fp = sizer.footprint(d, pose["cam"])
        box = cv2.boxPoints(cv2.minAreaRect(fp.astype(np.float32)))
        p, _ = cv2.projectPoints(np.c_[box, np.zeros(4)].astype(np.float64), pose["rvec"], pose["tvec"], K, dist)
        cv2.polylines(out, [np.int32(p.reshape(-1, 2))], True, (0, 0, 255), 3, cv2.LINE_AA)
        x, y = p.reshape(-1, 2).min(0)
        t = f"flat: {f['flat_length_mm']:.0f} x {f['flat_width_mm']:.0f} mm"
        for col, th in (((0, 0, 0), 8), ((255, 255, 255), 3)):
            cv2.putText(out, t, (int(x), int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, th, cv2.LINE_AA)
    return out


def main():
    K, dist, size = sizer.load_calibration()
    mat = sizer.load_mat()
    gt = json.load(open("data/renders/ground_truth.json"))
    frames, picked = [], 0
    for name in sorted(gt):
        if picked == N_PICK:
            break
        img = cv2.imread("data/renders/" + name)
        pose, fr = sizer.measure(img, K, dist, mat, size)
        # showcase photos where every fruit was measured confidently, at least one elongated
        if len(fr) != len(gt[name]["fruits"]) or not all(f["model"] != "partly hidden" and f["reliable"] for f in fr):
            continue
        if picked == 0 and not any(t["type"] == "lemon" for t in gt[name]["fruits"]):
            continue
        i = picked
        picked += 1
        ours = sizer.draw(img, pose, fr, K, dist, fs=1.1)
        # crop around the mat + fruit
        mw, mh = mat["size_mm"]
        pts = cv2.projectPoints(np.float64([[x, y, z] for x in (-mw / 2, mw / 2) for y in (-mh / 2, mh / 2) for z in (0, 90)]),
                                pose["rvec"], pose["tvec"], K, dist)[0].reshape(-1, 2)
        x0, y0 = np.clip(pts.min(0) - 40, 0, None).astype(int)
        x1, y1 = np.minimum(pts.max(0) + 40, [img.shape[1], img.shape[0]]).astype(int)
        box = (x0, y0, x1, y1)
        truth = ", ".join(f"{t['type']} {t['length_mm']:.1f}" + (f" x {t['width_mm']:.1f}" if t["length_mm"] != t["width_mm"] else "")
                          for t in gt[name]["fruits"])
        frames.append(caption(img, "Phone photo on the ArUco mat", f"camera tilt {gt[name]['camera_tilt_deg']:.0f} deg", box))
        frames.append(caption(ours, "Spheroid fit to the silhouette rays", f"true size (mm): {truth}", box))
        frames.append(caption(flat_view(img, pose, fr, K, dist), "Lab 8 flat method (red) for comparison",
                              "outline projected onto the table: always too big for 3-D fruit", box))
        if i == 0:
            cv2.imwrite("results/example_measured.jpg", cv2.resize(ours, (720, 960), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    w = max(max(f.size[0] for f in frames), 640)
    norm = []
    for f in frames:
        c = Image.new("RGB", (w, frames[0].size[1]), (245, 245, 245))
        c.paste(f, ((w - f.size[0]) // 2, 0))
        norm.append(c.convert("P", palette=Image.Palette.ADAPTIVE, colors=256, dither=Image.Dither.FLOYDSTEINBERG))
    norm[0].save("results/demo.gif", save_all=True, append_images=norm[1:], duration=[1400, 2600, 2400] * N_PICK, loop=0)
    print("wrote results/demo.gif and results/example_measured.jpg")


if __name__ == "__main__":
    main()
