"""A small, readable camera ISP (image signal processor) + an 'unprocessor' that makes realistic
raw images WITH ground truth.

Forward pipeline (what a camera does to the sensor data):
    raw Bayer (RGGB, 14-bit)  ->  black level + normalisation  ->  demosaic  ->  white balance
    ->  colour correction matrix (camera RGB -> sRGB)  ->  exposure  ->  sRGB gamma  ->  denoise
Unprocess (Brooks et al., "Unprocessing Images for Learned Raw Denoising", CVPR 2019): run those
steps backwards from an ordinary photo and add sensor noise. Because the original photo is known,
every stage of the forward pipeline can be scored (PSNR, SSIM, white-balance angular error).
"""
import cv2
import numpy as np

BLACK, WHITE = 64, 16383                  # 14-bit sensor, the values used in Lab 9
# camera RGB -> linear sRGB (rows sum to 1, so white stays white): a typical phone-sensor matrix
CCM = np.array([[1.62, -0.48, -0.14],
                [-0.22, 1.48, -0.26],
                [0.04, -0.52, 1.48]])


# ------------------------------------------------------------------ colour space helpers
def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def to_rgb_float(img_bgr8):
    return cv2.cvtColor(img_bgr8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def to_bgr8(rgb):
    return cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ unprocess (ground truth)
def mosaic(rgb):
    """RGGB Bayer mosaic of an H x W x 3 image (H, W even)."""
    m = np.zeros(rgb.shape[:2], rgb.dtype)
    m[0::2, 0::2] = rgb[0::2, 0::2, 0]
    m[0::2, 1::2] = rgb[0::2, 1::2, 1]
    m[1::2, 0::2] = rgb[1::2, 0::2, 1]
    m[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return m


def unprocess(img_bgr8, rng, gains=None, noise=1.0):
    """Photo -> realistic 14-bit raw. Returns (raw uint16, metadata, ground truth dict)."""
    h, w = img_bgr8.shape[:2]
    img = img_bgr8[:h - h % 2, :w - w % 2]
    lin = srgb_to_linear(to_rgb_float(img))                       # linear sRGB
    cam = np.clip(lin @ np.linalg.inv(CCM).T, 0, 1)                # sRGB -> camera RGB
    if gains is None:
        gains = np.array([rng.uniform(1.7, 2.4), 1.0, rng.uniform(1.4, 2.0)])   # illuminant
    cam = cam / gains                                              # undo white balance
    m = mosaic(cam)
    # sensor noise: shot noise (variance ~ signal) + read noise, then 14-bit quantisation
    shot, read = 0.0012 * noise, 0.0006 * noise
    m = m + rng.normal(0, 1, m.shape) * np.sqrt(np.clip(m, 0, None) * shot + read ** 2)
    raw = np.clip(np.round(m * (WHITE - BLACK) + BLACK), 0, WHITE).astype(np.uint16)
    meta = dict(black=BLACK, white=WHITE, pattern="RGGB", wb_gains=gains.tolist(), ccm=CCM.tolist())
    # Ground truth = what a PERFECT pipeline outputs from this sensor (full colour at every pixel,
    # no noise). Colours outside the camera's gamut were clipped above, so they cannot come back.
    truth = dict(camera_rgb=(cam * 1.0).astype(np.float32),
                 srgb=linear_to_srgb(np.clip(np.clip(cam * gains, 0, 1) @ CCM.T, 0, 1)).astype(np.float32))
    return raw, meta, truth


# ------------------------------------------------------------------ 1. black level
def normalize(raw, black=BLACK, white=WHITE):
    return np.clip((raw.astype(np.float32) - black) / (white - black), 0, 1)


# ------------------------------------------------------------------ 2. demosaic
def _masks(shape):
    r = np.zeros(shape, bool); r[0::2, 0::2] = True
    b = np.zeros(shape, bool); b[1::2, 1::2] = True
    g1 = np.zeros(shape, bool); g1[0::2, 1::2] = True           # green in a red row
    g2 = np.zeros(shape, bool); g2[1::2, 0::2] = True           # green in a blue row
    return r, g1, g2, b


def demosaic_nearest(m):
    out = np.zeros(m.shape + (3,), np.float32)
    R = m[0::2, 0::2]; G = (m[0::2, 1::2] + m[1::2, 0::2]) / 2; B = m[1::2, 1::2]
    for c, v in enumerate((R, G, B)):
        out[:, :, c] = np.kron(v, np.ones((2, 2), np.float32))[:m.shape[0], :m.shape[1]]
    return out


def demosaic_bilinear(m):
    """Lab 9: normalised convolution. Each channel = average of its known neighbours."""
    r, g1, g2, b = _masks(m.shape)
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    out = np.zeros(m.shape + (3,), np.float32)
    for c, mk in enumerate((r, g1 | g2, b)):
        num = cv2.filter2D(m * mk, -1, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(mk.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)
        out[:, :, c] = num / np.maximum(den, 1e-8)
    return out


def demosaic_mhc(m):
    """Malvar, He & Cutler (ICASSP 2004): bilinear + a Laplacian correction from the channel that
    IS known at that pixel. Four 5x5 linear filters, much sharper and fewer colour fringes."""
    k_g = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1],
                    [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], np.float32) / 8           # G at R or B
    k_row = np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1],
                      [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]], np.float32) / 8       # neighbours left/right
    k_col = k_row.T                                                                # neighbours above/below
    k_diag = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5],
                       [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], np.float32) / 8      # R at B, B at R
    f = lambda k: cv2.filter2D(m, -1, k, borderType=cv2.BORDER_REFLECT)
    G_, ROW, COL, DIAG = f(k_g), f(k_row), f(k_col), f(k_diag)
    r, g1, g2, b = _masks(m.shape)
    R = np.where(r, m, np.where(g1, ROW, np.where(g2, COL, DIAG)))
    G = np.where(g1 | g2, m, G_)
    B = np.where(b, m, np.where(g2, ROW, np.where(g1, COL, DIAG)))
    return np.clip(np.dstack([R, G, B]), 0, 1)


def demosaic_opencv(m, variant="EA"):
    """OpenCV's built-in demosaicing (edge-aware). OpenCV names Bayer patterns by the 2nd row/col,
    so an RGGB sensor is 'BayerBG'. VNG needs 8-bit input."""
    if variant == "VNG":
        u8 = (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_BayerBG2RGB_VNG).astype(np.float32) / 255
    u16 = (np.clip(m, 0, 1) * 65535 + 0.5).astype(np.uint16)
    return cv2.cvtColor(u16, cv2.COLOR_BayerBG2RGB_EA).astype(np.float32) / 65535


DEMOSAIC = {"nearest": demosaic_nearest, "bilinear (Lab 9)": demosaic_bilinear,
            "Malvar-He-Cutler": demosaic_mhc, "OpenCV edge-aware": demosaic_opencv,
            "OpenCV VNG (8-bit)": lambda m: demosaic_opencv(m, "VNG")}


# ------------------------------------------------------------------ 3. white balance
def wb_estimate(cam, method, meta=None):
    """Per-channel gains (G = 1). 'as-shot' = the camera's own estimate stored in the metadata."""
    px = cam.reshape(-1, 3)
    px = px[(px.max(1) < 0.98) & (px.min(1) > 0.002)]               # skip clipped / black pixels
    if method == "as-shot (metadata)":
        return np.array(meta["wb_gains"], np.float32)
    if method == "gray world":
        illum = px.mean(0)
    elif method == "white patch (99th pct)":
        illum = np.percentile(px, 99, axis=0)
    elif method == "shades of gray (p=6)":
        illum = np.power(np.mean(np.power(px, 6), 0), 1 / 6)
    else:                                                          # "none"
        return np.ones(3, np.float32)
    return (illum[1] / illum).astype(np.float32)


def angular_error(g_est, g_true):
    """Angle (deg) between the estimated and the true illuminant colour (1/gains)."""
    a, b = 1 / np.asarray(g_est, float), 1 / np.asarray(g_true, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


WB_METHODS = ["as-shot (metadata)", "gray world", "white patch (99th pct)", "shades of gray (p=6)", "none"]


# ------------------------------------------------------------------ full pipeline
def process(raw, meta, demosaic="Malvar-He-Cutler", wb="as-shot (metadata)", use_ccm=True,
            exposure=0.0, gamma=True, denoise=0.0, black_level=True):
    """Returns a dict of every stage (float RGB 0-1) and the WB gains used."""
    st = {}
    if black_level:
        m = normalize(raw, meta["black"], meta["white"])
    else:
        m = np.clip(raw.astype(np.float32) / meta["white"], 0, 1)
    st["1 raw mosaic"] = np.repeat(m[..., None], 3, 2)
    cam = DEMOSAIC[demosaic](m)
    st["2 demosaiced (camera RGB)"] = cam
    g = wb_estimate(cam, wb, meta)
    cam = np.clip(cam * g, 0, 1)
    st["3 white balanced"] = cam
    lin = np.clip(cam @ np.array(meta["ccm"]).T, 0, 1) if use_ccm else cam
    lin = np.clip(lin * 2 ** exposure, 0, 1)
    st["4 colour corrected (linear sRGB)"] = lin
    out = linear_to_srgb(lin) if gamma else lin
    if denoise > 0:
        u8 = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
        out = cv2.fastNlMeansDenoisingColored(u8, None, denoise, denoise, 7, 21).astype(np.float32) / 255
    st["5 final (sRGB)"] = out
    return st, g


def psnr(a, b):
    mse = np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2)
    return float(10 * np.log10(1 / max(mse, 1e-12)))
