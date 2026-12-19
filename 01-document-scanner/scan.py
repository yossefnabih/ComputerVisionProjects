"""Scan document / ID photos into flat, clean images (and optionally one PDF).

Examples
    python scan.py --input photos/page.jpg
    python scan.py --input photos/ --mode bw --paper a4 --pdf results/notes.pdf
    python scan.py --input photos/id.jpg --paper id --mode color --debug

--pdf writes a *searchable* PDF when Tesseract is installed (text layer from OCR),
otherwise a plain image PDF.
"""
import argparse
import glob
import io
import os

import cv2
import numpy as np

import scanner

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def list_inputs(path):
    if os.path.isdir(path):
        return sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith(EXTS))
    return sorted(glob.glob(path))


def pick_corners(img):
    """Manual fallback: click the 4 page corners (any order), then press any key."""
    pts, s = [], 900 / max(img.shape[:2])
    view = cv2.resize(img, None, fx=s, fy=s)

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / s, y / s))
            cv2.circle(view, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow("click 4 corners", view)

    cv2.imshow("click 4 corners", view)
    cv2.setMouseCallback("click 4 corners", on_click)
    while len(pts) < 4:
        if cv2.waitKey(50) == 27:
            break
    cv2.destroyAllWindows()
    return scanner.order_corners(pts) if len(pts) == 4 else None


def debug_sheet(img, q, warped, out):
    """Side-by-side: input with detected outline | flattened | final scan."""
    vis = img.copy()
    cv2.polylines(vis, [np.int32(q)], True, (0, 220, 0), max(2, img.shape[1] // 300), cv2.LINE_AA)
    for p in q:
        cv2.circle(vis, tuple(np.int32(p)), max(6, img.shape[1] // 120), (0, 0, 255), -1)
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if out.ndim == 2 else out
    h = 700
    tiles = [cv2.resize(t, (round(t.shape[1] * h / t.shape[0]), h)) for t in (vis, warped, out)]
    return np.hstack([np.pad(t, ((0, 0), (0, 10), (0, 0)), constant_values=255) for t in tiles])


def write_pdf(pages, path):
    """Searchable PDF via Tesseract if available, else an image-only PDF."""
    from PIL import Image
    imgs = [Image.fromarray(p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in pages]
    try:
        import pytesseract
        from pypdf import PdfReader, PdfWriter
        writer = PdfWriter()
        for im in imgs:
            pdf = pytesseract.image_to_pdf_or_hocr(im, extension="pdf")
            writer.add_page(PdfReader(io.BytesIO(pdf)).pages[0])
        with open(path, "wb") as f:
            writer.write(f)
        return "searchable (OCR text layer)"
    except Exception as e:                      # Tesseract or pypdf missing
        imgs[0].save(path, save_all=True, append_images=imgs[1:], resolution=150)
        return f"image-only ({type(e).__name__}: install Tesseract + pytesseract + pypdf for OCR)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="image file, glob or folder")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--mode", choices=["bw", "gray", "color"], default="bw")
    ap.add_argument("--paper", choices=list(scanner.PAPER), help="force a known aspect ratio")
    ap.add_argument("--pdf", help="also write all pages into this PDF")
    ap.add_argument("--debug", action="store_true", help="save a step-by-step sheet per image")
    ap.add_argument("--manual", action="store_true", help="click the corners if detection fails")
    args = ap.parse_args()

    files = list_inputs(args.input)
    if not files:
        raise SystemExit(f"No images found at {args.input}")
    os.makedirs(args.out, exist_ok=True)
    pages = []
    for f in files:
        img = cv2.imread(f)
        q, method = scanner.find_document(img)
        if q is None and args.manual:
            q, method = pick_corners(img), "manual"
        if q is None:
            print(f"{os.path.basename(f)}: page not found -> using the whole image (try --manual)")
            h, w = img.shape[:2]
            q = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        warped = scanner.warp_document(img, q, args.paper)
        out = scanner.enhance(warped, args.mode)
        stem = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(args.out, f"{stem}_scan.png"), out)
        if args.debug:
            cv2.imwrite(os.path.join(args.out, f"{stem}_debug.jpg"), debug_sheet(img, q, warped, out))
        pages.append(out)
        print(f"{os.path.basename(f)}: corners via {method}, output {out.shape[1]}x{out.shape[0]} px")
    if args.pdf:
        kind = write_pdf(pages, args.pdf)
        print(f"PDF with {len(pages)} page(s), {kind}: {args.pdf}")


if __name__ == "__main__":
    main()
