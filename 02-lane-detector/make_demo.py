"""Build results/demo.gif from three short segments: day (challenge clip), simulated night,
and simulated drift (lane-departure warning).

Usage:  python make_demo.py
"""
import cv2
import numpy as np
from PIL import Image

import lanes
from detect import simulate_drift, simulate_night

SEGMENTS = [("videos/challenge.mp4", 0, 90, "day", "Day: curve, shadows, car hood"),
            ("videos/challenge.mp4", 0, 90, "night", "Simulated night"),
            ("videos/solidYellowLeft.mp4", 0, 150, "drift", "Simulated drift -> departure warning")]
W, STEP = 520, 3            # output width, keep every 3rd frame (25 fps -> ~8 fps)


def main():
    frames = []
    for path, start, end, mode, caption in SEGMENTS:
        cap = cv2.VideoCapture(path)
        p = lanes.Params()
        tr = None
        for i in range(end):
            ok, f = cap.read()
            if not ok:
                break
            if mode == "night":
                f = simulate_night(f)
            if mode == "drift":
                f = simulate_drift(f, i)
            tr = tr or lanes.LaneTracker(p, f.shape)
            state, _, _, _ = lanes.process_frame(f, tr, p)
            if i < start or i % STEP:
                continue
            out = lanes.draw(f, state, p, tr.offset())
            h, w = out.shape[:2]
            cv2.putText(out, caption, (int(0.02 * w), int(0.97 * h)), cv2.FONT_HERSHEY_SIMPLEX,
                        w / 960 * 0.8, (255, 255, 255), max(2, w // 480), cv2.LINE_AA)
            out = cv2.resize(out, (W, round(h * W / w)), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))
    # ffmpeg builds one good palette over ALL frames (day + night); fall back to Pillow if missing
    import os, shutil, subprocess, tempfile
    if shutil.which("ffmpeg"):
        tmp = tempfile.mkdtemp()
        for i, f in enumerate(frames):
            f.save(os.path.join(tmp, f"{i:04d}.png"))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "8", "-i", os.path.join(tmp, "%04d.png"),
                        "-vf", "split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none",
                        "-loop", "0", "results/demo.gif"], check=True)
        shutil.rmtree(tmp)
    else:
        frames = [f.quantize(colors=128) for f in frames]
        frames[0].save("results/demo.gif", save_all=True, append_images=frames[1:], duration=125, loop=0)
    print(f"wrote results/demo.gif ({len(frames)} frames)")


if __name__ == "__main__":
    main()
