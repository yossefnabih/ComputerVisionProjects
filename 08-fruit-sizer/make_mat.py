"""Printable measuring mat: A4 sheet with 4 ArUco markers (DICT_4X4_50, ids 0-3) and a mm ruler.

Each marker is detected on its own, so fruit may cover part of the mat (a chessboard would fail as
soon as one corner is hidden). Print at 100 % scale; check the 100 mm scale bar with a ruler.

Outputs: mat/mat.pdf, mat/mat.png, mat/mat.json (marker corner positions in mm, mat frame)
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

MAT_W, MAT_H = 210.0, 297.0          # A4 portrait (mm); origin at the mat centre, x right, y up
MARKER = 40.0                        # marker side (mm)
INSET = 12.0                         # marker distance from the paper edge (mm)
DPI = 300


def marker_layout():
    """Corner coordinates (mm, z = 0) of markers 0-3: TL, TR, BR, BL of the mat; each marker's
    corners in OpenCV order (top-left, top-right, bottom-right, bottom-left as printed)."""
    hw, hh = MAT_W / 2, MAT_H / 2
    tops = {0: (-hw + INSET, hh - INSET), 1: (hw - INSET - MARKER, hh - INSET),
            2: (hw - INSET - MARKER, -hh + INSET + MARKER), 3: (-hw + INSET, -hh + INSET + MARKER)}
    out = {}
    for i, (x, y) in tops.items():
        out[i] = [[x, y, 0], [x + MARKER, y, 0], [x + MARKER, y - MARKER, 0], [x, y - MARKER, 0]]
    return out


def render():
    px = lambda mm: int(round(mm / 25.4 * DPI))
    W, H = px(MAT_W), px(MAT_H)
    img = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, c in marker_layout().items():
        x, y = c[0][0] + MAT_W / 2, MAT_H / 2 - c[0][1]          # mm from the paper's top-left
        m = cv2.aruco.generateImageMarker(d, i, px(MARKER))
        img[px(y):px(y) + m.shape[0], px(x):px(x) + m.shape[1]] = m
    # 100 mm scale bar with mm ticks (to check the print scale)
    x0, y0 = px(55), px(MAT_H - 20)
    cv2.line(img, (x0, y0), (x0 + px(100), y0), 0, 3)
    for k in range(101):
        L = px(4) if k % 10 == 0 else px(2)
        cv2.line(img, (x0 + px(k), y0), (x0 + px(k), y0 - L), 0, 2)
    cv2.putText(img, "100 mm - check with a ruler", (x0, y0 + px(7)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
    cv2.putText(img, "CSE381 fruit sizer mat (A4, print at 100 %)", (px(55), px(20)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
    return img


def main():
    os.makedirs("mat", exist_ok=True)
    img = render()
    cv2.imwrite("mat/mat.png", img)
    Image.fromarray(img).convert("RGB").save("mat/mat.pdf", resolution=DPI)
    json.dump({"dictionary": "DICT_4X4_50", "size_mm": [MAT_W, MAT_H], "marker_mm": MARKER,
               "markers": marker_layout()}, open("mat/mat.json", "w"), indent=1)
    print("wrote mat/mat.pdf, mat/mat.png, mat/mat.json")


if __name__ == "__main__":
    main()
