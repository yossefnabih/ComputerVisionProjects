"""Measure the fruit in one or more photos taken on the printed mat.

Usage
    python measure.py --input examples/img_00.jpg
    python measure.py --input photos/ --out results/measured
Writes an annotated image per photo (+ a CSV of all fruit) and prints the sizes.
Photos must be uncropped 3:4 shots from the calibrated camera (see calibration.json),
or use --calibration with your own camera's file (calibrate with any chessboard method).
"""
import argparse
import csv
import glob
import os

import cv2

import sizer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="image, glob or folder")
    ap.add_argument("--out", default="results/measured")
    ap.add_argument("--calibration", default=os.path.join(sizer.HERE, "calibration.json"))
    args = ap.parse_args()
    K, dist, size = sizer.load_calibration(args.calibration)
    mat = sizer.load_mat()
    pattern = os.path.join(args.input, "*") if os.path.isdir(args.input) else args.input
    files = sorted(f for f in glob.glob(pattern) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for f in files:
        img = cv2.imread(f)
        if img.shape[0] < img.shape[1]:
            print(f"{os.path.basename(f)}: landscape photo - rotate it to portrait (the calibration is portrait)")
            continue
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        pose, fruits = sizer.measure(img, K, dist, mat, size)
        name = os.path.basename(f)
        if pose is None:
            print(f"{name}: no ArUco marker found - keep at least one mat marker fully visible")
            continue
        print(f"{name}: markers {pose['markers']}, pose RMS {pose['rms']:.2f} px, camera {pose['cam'][2]:.0f} mm above the mat")
        for i, fr in enumerate(fruits):
            txt = (f"length {fr['length_mm']:.1f} x width {fr['width_mm']:.1f} mm" if fr["model"] == "spheroid"
                   else f"diameter {fr['length_mm']:.1f} mm")
            print(f"   fruit {i + 1}: {txt}, ~{fr['volume_cm3']:.0f} cm3, ~{fr['weight_g']:.0f} g "
                  f"(flat method would say {fr['flat_length_mm']:.0f} x {fr['flat_width_mm']:.0f} mm)")
            rows.append(dict(photo=name, fruit=i + 1, model=fr["model"], length_mm=round(fr["length_mm"], 1),
                             width_mm=round(fr["width_mm"], 1), volume_cm3=round(fr["volume_cm3"], 1),
                             weight_g=round(fr["weight_g"]), x_mm=round(fr["x"], 1), y_mm=round(fr["y"], 1)))
        cv2.imwrite(os.path.join(args.out, os.path.splitext(name)[0] + "_measured.jpg"),
                    sizer.draw(img, pose, fruits, K, dist), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if rows:
        with open(os.path.join(args.out, "fruit.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} fruit to {args.out}/fruit.csv + annotated images")


if __name__ == "__main__":
    main()
