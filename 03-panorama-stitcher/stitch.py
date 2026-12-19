"""N-image panorama stitcher (SIFT + RANSAC + multi-band blending).

Usage:
    python stitch.py --images photos/*.jpg --out results/panorama.jpg
The images can be given in any order: the order is found automatically.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

from utils import (build_graph, crop_to_content, crop_to_rectangle, detect, estimate_focal,
                   homographies_to_reference, resize_longest_side, to_cylinder, warp_all,
                   warp_and_blend)


def report(files, graph):
    print("Pairwise RANSAC inliers / ratio-test matches:")
    for (i, j), (_, n_in, n_good) in sorted(graph.items()):
        if i < j:
            print(f"  {os.path.basename(files[i]):>16} <-> {os.path.basename(files[j]):<16}"
                  f" {n_in:4d} / {n_good:<4d} ({100 * n_in / n_good:.1f}%)")


def align(images, files, projection="auto", ratio=0.75, ransac=3.0, features=4000, verbose=False):
    """Match, order and align the images. Returns the (possibly cylinder-warped) images, their
    transforms to the reference, validity masks, the match graph and the projection used."""
    log = print if verbose else (lambda *a, **k: None)
    sift = cv2.SIFT_create(nfeatures=features)
    feats = [detect(im, sift) for im in images]
    graph = build_graph(feats, ratio=ratio, ransac_thresh=ransac)
    if verbose:
        report(files, graph)
    ref, H_to_ref, order = homographies_to_reference(len(images), graph)
    log("Reference image:", os.path.basename(files[ref]))
    log("Stitch order   :", " -> ".join(os.path.basename(files[i]) for i in order))
    skipped = [os.path.basename(f) for f, H in zip(files, H_to_ref) if H is None]
    if skipped:
        log("Skipped (no overlap found):", ", ".join(skipped))
    if projection in ("auto", "planar"):
        try:
            warp_all(images, H_to_ref)                 # cheap size check of the planar canvas
            log("Projection     : planar")
            return dict(images=images, H=H_to_ref, masks=None, graph=graph, projection="planar")
        except RuntimeError as e:
            if projection == "planar":
                raise
            log("Planar projection failed ->", e, "\nSwitching to cylindrical projection.")
    f = estimate_focal(graph, images[0].shape, default=max(images[0].shape[:2]))
    log(f"Projection     : cylindrical, estimated focal length f = {f:.0f} px")
    cyl = [to_cylinder(im, f) for im in images]
    masks = [to_cylinder(np.full(im.shape[:2], 255, np.uint8), f) for im in images]
    feats = [detect(c, sift) for c in cyl]
    graph = build_graph(feats, ratio=ratio, ransac_thresh=ransac, model="affine")
    _, H_to_ref, _ = homographies_to_reference(len(cyl), graph)
    return dict(images=cyl, H=H_to_ref, masks=masks, graph=graph, projection="cylindrical")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", required=True, help="input photos (any order, globs allowed)")
    ap.add_argument("--out", default="results/panorama.jpg")
    ap.add_argument("--max-size", type=int, default=1200, help="longest side used for processing")
    ap.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio-test threshold")
    ap.add_argument("--ransac", type=float, default=3.0, help="RANSAC reprojection threshold (px)")
    ap.add_argument("--projection", choices=["auto", "planar", "cylindrical"], default="auto",
                    help="auto = planar, switching to cylindrical if the planar canvas blows up")
    ap.add_argument("--crop", action="store_true", help="crop to a clean rectangle (no black borders)")
    ap.add_argument("--features", type=int, default=4000, help="max SIFT features per image")
    ap.add_argument("--blend", choices=["multiband", "feather", "none"], default="multiband")
    args = ap.parse_args()

    files = sorted({f for p in args.images for f in glob.glob(p)})
    if len(files) < 2:
        raise SystemExit("Need at least 2 images.")
    images = [resize_longest_side(cv2.imread(f), args.max_size) for f in files]
    t0 = time.time()
    r = align(images, files, args.projection, args.ratio, args.ransac, args.features, verbose=True)
    pano, valid = warp_and_blend(r["images"], r["H"], valid_masks=r["masks"], blend=args.blend)
    pano = crop_to_rectangle(pano, valid) if args.crop else crop_to_content(pano, valid)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, pano)
    print(f"Panorama: {pano.shape[1]}x{pano.shape[0]} px from {sum(H is not None for H in r['H'])} images "
          f"in {time.time() - t0:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
