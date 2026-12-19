"""Quantitative evaluation without hand labels.

For every clip and configuration:
  * raw detection rate: % of frames where the per-frame fit (before tracking) finds BOTH lines
  * tracked rate:       % of frames where the tracker outputs both lines
  * jitter:             mean |frame-to-frame change| of each line's x at the bottom of the ROI (px).
                        Real lanes move smoothly, so large jitter = noisy or wrong detections.
  * offset:             mean and max |lateral offset| (m)

Usage:  python evaluate.py            (writes results/evaluation.md)
"""
import argparse
import os

import cv2
import numpy as np

import lanes
from detect import simulate_night

CONFIGS = {
    "full (colour mask + smoothing)": dict(color_mask=True, smooth=True),
    "no colour mask": dict(color_mask=False, smooth=True),
    "no smoothing": dict(color_mask=True, smooth=False),
    "edges only (no mask, no smoothing)": dict(color_mask=False, smooth=False),
}


def run(path, color_mask=True, smooth=True, night=False):
    p = lanes.Params(color_mask=color_mask)
    if not smooth:
        p.alpha, p.hold_frames, p.max_jump_frac = 1.0, 0, 10.0
    cap = cv2.VideoCapture(path)
    tr = None
    raw_both = tracked_both = n = 0
    xs, offs = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = simulate_night(f) if night else f
        tr = tr or lanes.LaneTracker(p, f.shape)
        state, fits, _, _ = lanes.process_frame(f, tr, p)
        n += 1
        raw_both += fits["left"] is not None and fits["right"] is not None
        both = state["left"] is not None and state["right"] is not None
        tracked_both += both
        yb = p.roi[0][1] * f.shape[0]
        xs.append([tr.x_at(state[s], yb) if state[s] is not None else np.nan for s in ("left", "right")])
        o = tr.offset()
        if o is not None:
            offs.append(abs(o))
    xs = np.array(xs)
    d = np.abs(np.diff(xs, axis=0))
    jitter = float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")
    return dict(n=n, raw=100 * raw_both / n, tracked=100 * tracked_both / n, jitter=jitter,
                off_mean=np.mean(offs) if offs else np.nan, off_max=np.max(offs) if offs else np.nan)


def run_drift(path, warn=0.5, period=150, amp=0.10):
    """Ground-truth test of the departure warning.

    Pass 1 runs on the original clip: lane centre offset o0(t) and lane width lw(t) px.
    Pass 2 shifts every frame sideways by a KNOWN s(t) px (simulate_drift), so the true offset is
    o0(t) - s(t) * 3.7 / lw(t). Compare the measured offset and the warning against that truth."""
    from detect import simulate_drift

    def passes(drift):
        p = lanes.Params()
        cap = cv2.VideoCapture(path)
        tr, out, t = None, [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            w = f.shape[1]
            g = simulate_drift(f, t, period, amp) if drift else f
            tr = tr or lanes.LaneTracker(p, g.shape)
            st, _, _, _ = lanes.process_frame(g, tr, p)
            yb = p.roi[0][1] * f.shape[0]
            lw = (tr.x_at(st["right"], yb) - tr.x_at(st["left"], yb)) if st["left"] and st["right"] else np.nan
            out.append((tr.offset() if tr.offset() is not None else np.nan, lw, amp * w * np.sin(2 * np.pi * t / period)))
            t += 1
        return np.array(out, float)

    base, drift = passes(False), passes(True)
    true = base[:, 0] - drift[:, 2] * lanes.LANE_WIDTH_M / base[:, 1]
    meas = drift[:, 0]
    ok = np.isfinite(true) & np.isfinite(meas)
    err = np.abs(meas[ok] - true[ok])
    t_warn, p_warn = np.abs(true[ok]) >= warn, np.abs(meas[ok]) >= warn
    tp = int((t_warn & p_warn).sum())
    prec = tp / max(1, p_warn.sum())
    rec = tp / max(1, t_warn.sum())
    return dict(n=int(ok.sum()), mae=float(err.mean()), p95=float(np.percentile(err, 95)),
                true_max=float(np.abs(true[ok]).max()), events=int(t_warn.sum()),
                prec=prec, rec=rec, f1=2 * prec * rec / max(1e-9, prec + rec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=["videos/solidWhiteRight.mp4", "videos/solidYellowLeft.mp4",
                                                    "videos/challenge.mp4"])
    ap.add_argument("--out", default="results/evaluation.md")
    args = ap.parse_args()
    lines = ["# Lane detector evaluation", "",
             "| Clip | Configuration | Frames | Raw both-lane detection | Tracked | Jitter (px/frame) |",
             "|---|---|---|---|---|---|"]
    summary = {}
    for v in args.videos:
        name = os.path.splitext(os.path.basename(v))[0]
        runs = [(k, cfg, False) for k, cfg in CONFIGS.items()] + [
            ("full, simulated NIGHT", CONFIGS["full (colour mask + smoothing)"], True),
            ("no colour mask, simulated NIGHT", CONFIGS["no colour mask"], True)]
        for label, cfg, night in runs:
            r = run(v, night=night, **cfg)
            summary[(name, label)] = r
            lines.append(f"| {name} | {label} | {r['n']} | {r['raw']:.1f} % | {r['tracked']:.1f} % | {r['jitter']:.2f} |")
            print(lines[-1])
    lines += ["", "Lateral offset (full configuration): " + ", ".join(
        f"{n}: mean {summary[(n, 'full (colour mask + smoothing)')]['off_mean']:.2f} m, "
        f"max {summary[(n, 'full (colour mask + smoothing)')]['off_max']:.2f} m"
        for n in dict.fromkeys(k[0] for k in summary))]
    lines += ["", "## Lane-departure warning vs ground truth (simulated drift, known shift)", "",
              "| Clip | Frames | Offset error (mean) | Offset error (95th pct) | Max true offset | Frames that should warn | Precision | Recall | F1 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for v in args.videos:
        name = os.path.splitext(os.path.basename(v))[0]
        r = run_drift(v)
        lines.append(f"| {name} | {r['n']} | {r['mae']:.3f} m | {r['p95']:.3f} m | {r['true_max']:.2f} m | "
                     f"{r['events']} | {r['prec']:.1%} | {r['rec']:.1%} | {r['f1']:.1%} |")
        print(lines[-1])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-1:]))


if __name__ == "__main__":
    main()
