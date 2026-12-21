"""Printable A4 campus sign with a 2 x 2 ArUco board (DICT_4X4_50, ids 10-13).

Four markers make the pose robust: any ONE visible marker is enough, so a hand or a passer-by can
cover part of the sign. Print at 100 % and stick it on a wall.
Outputs: poster/poster.pdf, poster/poster.png, poster/poster.json (marker corners in mm; origin at
the centre of the board, x right, y up, z out of the wall towards the viewer)
"""
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W_MM, H_MM = 210.0, 297.0
MARKER, GAP = 60.0, 14.0                 # marker side and gap (mm)
BOARD_CY = -20.0                         # board centre, mm below the poster centre
PX = 4                                   # px per mm in the PNG (~100 dpi)
IDS = [10, 11, 12, 13]                   # top-left, top-right, bottom-left, bottom-right


def layout():
    """Marker corners (mm) in the board frame: origin = board centre, y up."""
    out = {}
    half = MARKER + GAP / 2
    for k, mid in enumerate(IDS):
        col, row = k % 2, k // 2
        x0 = -half + col * (MARKER + GAP)
        y0 = half - row * (MARKER + GAP)
        out[mid] = [[x0, y0, 0], [x0 + MARKER, y0, 0], [x0 + MARKER, y0 - MARKER, 0], [x0, y0 - MARKER, 0]]
    return out


def font(size, bold=False):
    for n in (["DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "arial.ttf"]):
        for d in ("/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts"):
            if os.path.exists(os.path.join(d, n)):
                return ImageFont.truetype(os.path.join(d, n), size)
    return ImageFont.load_default()


def render():
    Wp, Hp = int(W_MM * PX), int(H_MM * PX)
    img = Image.new("RGB", (Wp, Hp), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, Wp, 34 * PX], fill=(18, 52, 110))
    d.text((12 * PX, 7 * PX), "MSA University", fill=(255, 255, 255), font=font(15 * PX // 2, True))
    d.text((12 * PX, 21 * PX), "Faculty of Engineering - point your phone here", fill=(220, 230, 255), font=font(5 * PX // 1))
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid, c in layout().items():
        x, y = c[0][0], c[0][1]
        px, py = int((W_MM / 2 + x) * PX), int((H_MM / 2 - (y + BOARD_CY)) * PX)
        m = cv2.aruco.generateImageMarker(dic, mid, int(MARKER * PX))
        img.paste(Image.fromarray(m).convert("RGB"), (px, py))
    d.text((12 * PX, (H_MM - 30) * PX), "CSE381 AR campus guide - ArUco DICT_4X4_50, ids 10-13, 60 mm",
           fill=(90, 90, 90), font=font(4 * PX))
    d.text((12 * PX, (H_MM - 22) * PX), "Print at 100 %; the markers must be 60 mm wide.", fill=(90, 90, 90), font=font(4 * PX))
    return img


def main():
    os.makedirs("poster", exist_ok=True)
    img = render()
    img.save("poster/poster.png")
    img.save("poster/poster.pdf", resolution=PX * 25.4)
    json.dump({"dictionary": "DICT_4X4_50", "poster_mm": [W_MM, H_MM], "board_centre_mm": [0.0, BOARD_CY],
               "marker_mm": MARKER, "markers": {str(k): v for k, v in layout().items()}},
              open("poster/poster.json", "w"), indent=1)
    print("wrote poster/poster.pdf, poster.png, poster.json")


if __name__ == "__main__":
    main()
