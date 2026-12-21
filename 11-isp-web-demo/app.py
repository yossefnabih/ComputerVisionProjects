"""Interactive 'Build your own ISP' web demo (Gradio).

Pick or upload a photo -> it is unprocessed into a 14-bit Bayer raw with the illuminant and sensor
noise you choose -> run it through YOUR pipeline (demosaic, white balance, CCM, exposure, gamma,
denoise) and see every stage, a zoomed artefact crop and the error against ground truth.

Run:   python app.py        then open http://127.0.0.1:7860
Deploy: works unchanged as a Hugging Face Space (SDK: gradio) - see README.
"""
import functools
import glob
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")     # no usage telemetry

import cv2
import gradio as gr
import numpy as np

import isp

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = sorted(glob.glob(os.path.join(HERE, "samples", "*.*")))
NAMES = [os.path.basename(s) for s in SAMPLES]


@functools.lru_cache(maxsize=16)
def make_raw(path, warmth, noise):
    """Unprocess once per (photo, illuminant, noise) and cache: moving the ISP sliders is then fast."""
    img = cv2.imread(path)
    h, w = img.shape[:2]
    s = min(1.0, 900 / max(h, w))
    img = cv2.resize(img, (round(w * s) // 2 * 2, round(h * s) // 2 * 2), interpolation=cv2.INTER_AREA)
    gains = np.array([1.5 + 1.0 * warmth, 1.0, 2.2 - 0.8 * warmth])   # warm light: weak blue
    raw, meta, truth = isp.unprocess(img, np.random.default_rng(0), gains=gains, noise=noise)
    return raw, meta, truth


def run(sample, upload, warmth, noise, demosaic, wb, ccm, exposure, gamma, denoise, zoom_x, zoom_y):
    path = upload if upload else os.path.join(HERE, "samples", sample)
    raw, meta, truth = make_raw(path, round(warmth, 2), round(noise, 2))
    st, gains = isp.process(raw, meta, demosaic=demosaic, wb=wb, use_ccm=ccm, exposure=exposure,
                            gamma=gamma, denoise=denoise)
    final = st["5 final (sRGB)"]
    gallery = [(np.clip(v, 0, 1), k[2:]) for k, v in st.items()]
    # zoomed crop: ground truth vs your pipeline (nearest-neighbour so pixels stay visible)
    h, w = final.shape[:2]
    c = 48
    y = int(np.clip(zoom_y / 100 * h, c, h - c)) - c // 2
    x = int(np.clip(zoom_x / 100 * w, c, w - c)) - c // 2
    big = lambda im: cv2.resize(np.clip(im[y:y + c, x:x + c], 0, 1), (288, 288), interpolation=cv2.INTER_NEAREST)
    zoom = np.hstack([big(truth["srgb"]), np.ones((288, 6, 3)), big(final)])
    p = isp.psnr(final, truth["srgb"])
    ang = isp.angular_error(gains, meta["wb_gains"])
    report = (f"**PSNR vs ground truth: {p:.2f} dB**  \n"
              f"White balance: gains R {gains[0]:.2f} / B {gains[2]:.2f} (true {meta['wb_gains'][0]:.2f} / "
              f"{meta['wb_gains'][2]:.2f}), angular error **{ang:.2f}°**  \n"
              f"Raw: {raw.shape[1]}x{raw.shape[0]} RGGB, 14-bit, black level {meta['black']}")
    return gallery, np.clip(final, 0, 1), zoom, report


def build():
    with gr.Blocks(title="Build-your-own ISP") as demo:
        gr.Markdown("# Build-your-own ISP\nA photo is turned back into a **14-bit Bayer raw** (with the light colour and "
                    "sensor noise you pick). Then *your* pipeline develops it. Every stage is shown and scored "
                    "against the ground truth.")
        with gr.Row():
            with gr.Column(scale=1):
                sample = gr.Dropdown(NAMES, value="building.jpg" if "building.jpg" in NAMES else NAMES[0], label="Sample photo")
                upload = gr.Image(type="filepath", label="...or upload your own", height=140)
                gr.Markdown("**Scene / sensor**")
                warmth = gr.Slider(0, 1, 0.6, step=0.05, label="Light colour: cool (0) to warm (1)")
                noise = gr.Slider(0, 4, 1, step=0.25, label="Sensor noise (ISO): 0 = clean, 4 = night")
                gr.Markdown("**Your ISP**")
                demosaic = gr.Dropdown(list(isp.DEMOSAIC), value="Malvar-He-Cutler", label="Demosaicing")
                wb = gr.Dropdown(isp.WB_METHODS, value="shades of gray (p=6)", label="White balance")
                ccm = gr.Checkbox(True, label="Colour correction matrix")
                exposure = gr.Slider(-2, 2, 0, step=0.1, label="Exposure (EV)")
                gamma = gr.Checkbox(True, label="sRGB gamma")
                denoise = gr.Slider(0, 15, 0, step=1, label="Denoise (non-local means h)")
                gr.Markdown("**Zoom position (%)**")
                zx = gr.Slider(0, 100, 40, step=1, label="x")
                zy = gr.Slider(0, 100, 30, step=1, label="y")
            with gr.Column(scale=2):
                report = gr.Markdown()
                final = gr.Image(label="Final image", height=420)
                zoom = gr.Image(label="Zoom: ground truth (left) vs your pipeline (right)", height=300)
                gallery = gr.Gallery(label="Every stage", columns=5, height=220)
        inputs = [sample, upload, warmth, noise, demosaic, wb, ccm, exposure, gamma, denoise, zx, zy]
        outputs = [gallery, final, zoom, report]
        for comp in inputs:
            comp.change(run, inputs, outputs)
        demo.load(run, inputs, outputs)
    return demo


if __name__ == "__main__":
    build().launch()
