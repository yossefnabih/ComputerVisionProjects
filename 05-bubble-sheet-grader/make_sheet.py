"""Create the printable answer sheet and its layout file.

Outputs (template/):
  sheet.png    A4 at 150 dpi (1240 x 1754 px), the image the grader warps photos onto
  sheet.pdf    the same page, ready to print
  layout.json  marker centres + every bubble's (x, y, radius) in sheet.png pixels

Layout: 4 black corner markers, a 6-digit student-ID grid, and 40 questions (A-E) in two columns.
Bubbles are empty circles (no letter inside) so the ink inside a bubble is always the student's.

Usage:  python make_sheet.py [--questions 40]
"""
import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1240, 1754                  # A4 at 150 dpi
MARK = 50                          # corner marker size (px)
MARK_C = [(75, 75), (W - 75, 75), (W - 75, H - 75), (75, H - 75)]    # TL, TR, BR, BL
R = 15                             # bubble radius (px) ~ 5 mm diameter
OPTIONS = "ABCDE"
ID_DIGITS = 6
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts"]


def font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "arial.ttf"]
    for d in FONT_DIRS:
        for n in names:
            if os.path.exists(os.path.join(d, n)):
                return ImageFont.truetype(os.path.join(d, n), size)
    return ImageFont.load_default()


def layout(n_questions=40):
    bubbles = []
    # student ID: 6 columns x digits 0-9
    for c in range(ID_DIGITS):
        for d in range(10):
            bubbles.append(dict(kind="id", col=c, val=d, x=150 + c * 44, y=318 + d * 38, r=R))
    # questions: two columns of 20
    per_col = (n_questions + 1) // 2
    for q in range(n_questions):
        col, row = divmod(q, per_col)
        x0, y = 150 + col * 540, 770 + row * 44
        for o, letter in enumerate(OPTIONS):
            bubbles.append(dict(kind="q", q=q + 1, opt=letter, x=x0 + 90 + o * 62, y=y, r=R))
    return dict(size=[W, H], markers=MARK_C, marker_size=MARK, options=OPTIONS,
                n_questions=n_questions, id_digits=ID_DIGITS, bubbles=bubbles)


def render(lay):
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    for cx, cy in lay["markers"]:
        d.rectangle([cx - MARK // 2, cy - MARK // 2, cx + MARK // 2, cy + MARK // 2], fill=0)
    d.text((150, 120), "CSE381 Computer Vision - Multiple-Choice Answer Sheet", fill=0, font=font(31, True))
    d.text((150, 180), "Name: ______________________________", fill=0, font=font(26))
    d.text((150, 236), "Student ID", fill=0, font=font(24, True))
    for c in range(lay["id_digits"]):                 # boxes to write the digits in
        x = 150 + c * 44
        d.rectangle([x - 18, 268, x + 18, 300], outline=0, width=2)
    for b in lay["bubbles"]:
        d.ellipse([b["x"] - b["r"], b["y"] - b["r"], b["x"] + b["r"], b["y"] + b["r"]], outline=0, width=2)
        if b["kind"] == "id" and b["col"] == 0:
            d.text((b["x"] - 42, b["y"] - 13), str(b["val"]), fill=90, font=font(20))
    # instructions box
    d.rectangle([520, 236, 1150, 690], outline=0, width=2)
    lines = ["Instructions", "", "- Use a dark pen or a soft pencil.", "- Fill ONE bubble completely:",
             "", "- Do not tick or cross bubbles.", "- To change an answer, erase fully",
             "  and fill the new bubble.", "- Write AND fill your 6-digit ID.", "- Do not fold this sheet."]
    for i, t in enumerate(lines):
        d.text((545, 255 + i * 40), t, fill=0, font=font(24, bold=(i == 0)))
    d.ellipse([890, 415 - R, 890 + 2 * R, 415 + R], fill=0)           # example of a filled bubble
    # question columns
    per_col = (lay["n_questions"] + 1) // 2
    for col in range(2):
        x0 = 150 + col * 540
        for o, letter in enumerate(lay["options"]):
            d.text((x0 + 90 + o * 62 - 8, 722), letter, fill=0, font=font(24, True))
    for b in lay["bubbles"]:
        if b["kind"] == "q" and b["opt"] == "A":
            d.text((b["x"] - 82, b["y"] - 14), f"{b['q']:>2}.", fill=0, font=font(24))
    d.text((150, H - 120), "Graded automatically - keep all marks inside the bubbles.", fill=110, font=font(20))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=40)
    ap.add_argument("--out", default="template")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lay = layout(args.questions)
    img = render(lay)
    img.save(os.path.join(args.out, "sheet.png"))
    img.convert("RGB").save(os.path.join(args.out, "sheet.pdf"), resolution=150)
    json.dump(lay, open(os.path.join(args.out, "layout.json"), "w"), indent=0)
    print(f"wrote {args.out}/sheet.png, sheet.pdf, layout.json ({len(lay['bubbles'])} bubbles)")


if __name__ == "__main__":
    main()
