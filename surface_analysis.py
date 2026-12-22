"""Scale-pattern analysis from the paper (no training, numpy and Pillow only; no Streamlit code here).

S  scale slope: slope of log2 brightness-variation (Haar) energy over 2, 4, 8, 16 and 32 px. S > 0 reads as gravel.
   A simplified form of the wavelet energy index of Shin and Hryciw (2004).
C  fine contrast: log10 of the 2-8 px variation over mean brightness. Separates sand from silt-clay.
Blur raises S, so fine soil can read as gravel. "Not gravel" stays reliable under blur; "gravel" does not.
"""
import io

import numpy as np
from PIL import Image

SCALES = (2, 4, 8, 16, 32)
CROP = 256               # analysed centre crop, px
C_THRESHOLD = -0.8744    # fitted in the paper (table T12)
MIN_SHARPNESS = 2.5      # below this, a gravel reading is not accepted (tables T16 and T23)
LONG_SIDE = 1280         # dataset camera photos were reduced to this long side
MAX_LONG, MIN_LONG = 1600, 1040   # range of long sides in the paper's photos
BLUR_STEPS = tuple(np.round(np.arange(0, 1.61, 0.1), 1).tolist())
# Reference values from the paper's 3,379 photos: energy by scale (25th, 50th, 75th percentile, centred log2) and S (5th to 95th)
SIGNATURE = {
    "Gravel": ((-1.666, -.699, -.117, .519, 1.000), (-1.284, -.589, -.014, .672, 1.253), (-.983, -.468, .128, .859, 1.486)),
    "Sand": ((-.033, .408, .243, -.608, -1.804), (.523, .699, .363, -.291, -1.296), (1.040, 1.006, .494, .021, -.783)),
    "Silt-Clay": ((-.354, .263, -.161, -.875, -1.625), (.698, .645, .106, -.503, -.868), (1.367, 1.037, .338, -.055, -.017)),
}
S_RANGE = {"finer": (-1.098, .543), "Gravel": (.323, 1.045)}


def load_grey(data):
    """Greyscale photo at the paper's pixel scale. S depends on pixel scale, so large photos are reduced and small ones never enlarged."""
    im = Image.open(io.BytesIO(data))
    size = im.size
    if max(size) > MAX_LONG:
        f = LONG_SIDE / max(size)
        im = im.convert("RGB").resize((round(size[0] * f), round(size[1] * f)), Image.LANCZOS)
    im = im.convert("L")
    if min(im.size) < CROP:
        raise ValueError(f"{size[0]} x {size[1]} px")
    return np.asarray(im), size


def centre(a, n=CROP):
    h, w = a.shape
    return a[h // 2 - n // 2:h // 2 + n // 2, w // 2 - n // 2:w // 2 + n // 2]


def _filter(a, k, mode="reflect"):
    r = len(k) // 2
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in (0, 1)], mode=mode)
        n = a.shape[ax]
        a = sum(w * (p[i:i + n] if ax == 0 else p[:, i:i + n]) for i, w in enumerate(k))
    return a


def gauss(a, sigma, mode="reflect"):
    n = int(round(sigma * 8 + 1)) | 1
    x = np.arange(n) - n // 2
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return _filter(a, (k / k.sum()).astype(np.float32), mode)


def blur(crop, sigma):
    a = crop.astype(np.float32)
    return np.round(gauss(a, sigma)) if sigma > 0 else a


def energy(a):
    """Haar detail energy at each scale: the drop in mean square after each 2 x 2 averaging step."""
    a = np.asarray(a, np.float32)
    m = float(a.mean())
    a = a - m
    ms = [float((a.astype(np.float64) ** 2).mean())]
    for _ in SCALES:
        a = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4
        ms.append(float((a.astype(np.float64) ** 2).mean()))
    return -np.diff(ms) + 1e-9, m


def slope(e):
    return float((np.log2(e) * np.arange(-2, 3)).sum(-1) / 10)


def sharpness(a):
    p = np.pad(np.asarray(a, np.float32), 1, mode="reflect")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * p[1:-1, 1:-1]
    return float(np.log10(lap.var() + 1e-3))


def measure(crop):
    e, m = energy(crop)
    lg = np.log2(e)
    return dict(S=slope(e), C=float(np.log10(np.sqrt(e[:3].sum()) / (m + 1))), sharpness=sharpness(crop), signature=(lg - lg.mean()).tolist())


def decide(r, long_side):
    """Soil group from the two-threshold rule, and how far the answer can be trusted."""
    group = "Gravel" if r["S"] > 0 else "Sand" if r["C"] > C_THRESHOLD else "Silt-Clay"
    if long_side < MIN_LONG:
        return group, "size"
    if group != "Gravel":
        return group, "ok"
    return group, "retake" if r["sharpness"] < MIN_SHARPNESS else "check"


def blur_curve(crop):
    """S after adding each blur level, and the blur at which a 'not gravel' answer turns into 'gravel' (None if it never does)."""
    s = [slope(energy(blur(crop, b))[0]) for b in BLUR_STEPS]
    flip = None
    if s[0] <= 0:
        for i in range(1, len(s)):
            if s[i] > 0:
                flip = BLUR_STEPS[i - 1] + (BLUR_STEPS[i] - BLUR_STEPS[i - 1]) * -s[i - 1] / (s[i] - s[i - 1])
                break
    return s, flip


def maps(crop):
    """Local fine energy (2-8 px), coarse energy (16-32 px), scale slope, gradient strength and shadow mask."""
    a = crop.astype(np.float32)
    es, b = [], a
    for i in range(5):
        p, q, r, s = b[::2, ::2], b[::2, 1::2], b[1::2, ::2], b[1::2, 1::2]
        e = ((p - q + r - s) / 4) ** 2 + ((p + q - r - s) / 4) ** 2 + ((p - q - r + s) / 4) ** 2
        es.append(gauss(np.kron(e, np.ones((2 ** (i + 1),) * 2, np.float32)), 14, "symmetric") + 1e-3)
        b = (p + q + r + s) / 4
    es = np.stack(es, -1)
    gy, gx = np.gradient(gauss(a, 1.0))
    return dict(fine=np.log10(es[..., :3].sum(-1)), coarse=np.log10(es[..., 3:].sum(-1)),
                slope=(np.log2(es) * np.arange(-2, 3)).sum(-1) / 10, gradient=np.hypot(gx, gy),
                shadow=gauss(a, 1.5) <= gauss(a, 20) * 0.92)
