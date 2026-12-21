"""A sharp summer ground photo for campus: the 3-inch photo's detail with NAIP's summer colors.

The KyFromAbove 3-inch photo (0.2 m) is sharp but leaf-off: brown grass, bare trees, long winter
shadows. NAIP (0.6 m, graded) has the right season but is soft up close. A seasonal color map keeps the
best of each: per color channel, NAIP over the 3-inch photo at NAIP's 0.6 m pixels says how much to
change each spot (brown winter grass to summer green, winter light to NAIP's grade); the full 0.2 m
3-inch photo times that map keeps its sharp edges and fine color differences in summer colors.

The two photos are first lined up: a phase correlation of their brightness at NAIP's resolution
gives the shift (a metre or so is typical between surveys), applied before mixing.

  python scripts/pansharpen_ground.py

Writes data/imagery/campus_summer.jpg (+ .json) on the campus3in grid.
"""
import json
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter
from common import DATA

Image.MAX_IMAGE_PIXELS = None
IMG = DATA / "imagery"
GAIN_SMOOTH = 0.7     # smoothing of the seasonal color map, in NAIP pixels (0.6 m)
GAIN_CLAMP = (0.25, 4.0)  # limits, so a summer tree over winter grass doesn't turn into a smear
FALLBACK_HI = (1.8, 2.8)   # brightening by more than this (winter shadow): fade to plain NAIP
FALLBACK_LO = (0.35, 0.5)  # darkening by more than this (summer tree crown): fade to plain NAIP
STRIP = 700           # rows per strip (memory)


def lum(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def srgb_to_lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)


def phase_shift(a, b):
    """Shift (dy, dx) in pixels that best lines b up onto a (both 2-D, same size)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    R = A * np.conj(B); R /= np.abs(R) + 1e-9
    r = np.real(np.fft.ifft2(R))
    dy, dx = np.unravel_index(np.argmax(r), r.shape)
    if dy > a.shape[0] // 2: dy -= a.shape[0]
    if dx > a.shape[1] // 2: dx -= a.shape[1]
    peak = r.max() / (np.abs(r).mean() + 1e-9)
    return int(dy), int(dx), float(peak)


def main():
    m3 = json.loads((IMG / "campus3in.json").read_text())
    naip_layer = "sharp_graded" if (IMG / "sharp_graded.jpg").exists() else "sharp"
    mn = json.loads((IMG / f"{naip_layer}.json").read_text())
    n = m3["px"]; res = m3["res"]
    # the NAIP crop covering the 3-inch square, upsampled onto the 3-inch grid
    f = res / mn["res"]
    c0 = (m3["x_min"] - mn["x_min"]) / mn["res"]
    r0 = ((mn["y_min"] + mn["size"]) - (m3["y_min"] + m3["size"])) / mn["res"]
    naip = Image.open(IMG / f"{naip_layer}.jpg").convert("RGB")
    box = (c0, r0, c0 + n * f, r0 + n * f)
    naip_up = naip.resize((n, n), Image.BICUBIC, box=box)

    hi = Image.open(IMG / "campus3in.jpg").convert("RGB")
    # alignment, measured at NAIP's resolution on the middle 2/3 of the square
    small = int(n * f)
    a = lum(np.asarray(naip.crop(tuple(int(round(v)) for v in box)).resize((small, small)), np.float32))
    b = lum(np.asarray(hi.resize((small, small), Image.BILINEAR), np.float32))
    k0, k1 = small // 6, small - small // 6
    dy, dx, peak = phase_shift(a[k0:k1, k0:k1], b[k0:k1, k0:k1])
    sx, sy = int(round(dx / f)), int(round(dy / f))  # in 3-inch pixels
    print(f"alignment: 3-inch photo off by {dx * mn['res']:+.1f} m E, {-dy * mn['res']:+.1f} m N (peak {peak:.0f})")
    hi = hi.transform(hi.size, Image.AFFINE, (1, 0, -sx, 0, 1, -sy), resample=Image.BILINEAR)

    # Seasonal color map: per channel, summer (NAIP) over winter (3-inch) at NAIP's own 0.6 m pixels,
    # in linear light. Multiplying the full-resolution 3-inch photo by it keeps every 0.2 m pixel's
    # detail and local color differences (pavers, curbs, paint) and moves its colors to summer and to
    # NAIP's grade. The map changes at 0.6 m, so color can only bleed across an edge by about that much.
    P_s = srgb_to_lin(np.asarray(naip.resize((small, small), Image.BICUBIC, box=box), np.float32) / 255)
    I_s = srgb_to_lin(np.asarray(hi.resize((small, small), Image.BOX), np.float32) / 255)
    P_s = gaussian_filter(P_s, (GAIN_SMOOTH, GAIN_SMOOTH, 0)); I_s = gaussian_filter(I_s, (GAIN_SMOOTH, GAIN_SMOOTH, 0))
    gain = np.clip((P_s + 0.01) / (I_s + 0.01), *GAIN_CLAMP).astype(np.float32)
    # where the seasons disagree too much to map one onto the other, use NAIP's own (softer) colors:
    # deep winter shadows that summer has in sun (brightening them only lifts noise into blue-teal
    # blotches), and summer tree crowns over bare winter ground (the 3D trees stand there anyway)
    gl = lum(gain)
    fall = np.maximum(np.clip((gl - FALLBACK_HI[0]) / (FALLBACK_HI[1] - FALLBACK_HI[0]), 0, 1),
                      np.clip((FALLBACK_LO[1] - gl) / (FALLBACK_LO[1] - FALLBACK_LO[0]), 0, 1))
    fall = gaussian_filter(fall, 1.5).astype(np.float32)
    up_img = lambda a: Image.fromarray(a, mode="F").resize((n, n), Image.BILINEAR)
    gain_img = [up_img(gain[..., c]) for c in range(3)]
    fall_img = up_img(fall)
    hia = np.asarray(hi, np.float32) / 255
    up = np.asarray(naip_up, np.float32) / 255
    out = np.empty((n, n, 3), np.uint8)
    for r in range(0, n, STRIP):
        rows = (0, r, n, min(r + STRIP, n))
        g = np.stack([np.asarray(gi.crop(rows), np.float32) for gi in gain_img], -1)
        w = np.asarray(fall_img.crop(rows), np.float32)[..., None]
        q = srgb_to_lin(hia[r:r + STRIP]) * g * (1 - w) + srgb_to_lin(up[r:r + STRIP]) * w
        out[r:r + STRIP] = (lin_to_srgb(q) * 255 + 0.5).astype(np.uint8)
    print(f"fell back to NAIP colors on {100 * (fall > 0.5).mean():.1f}% of the square")
    Image.fromarray(out).save(IMG / "campus_summer.jpg", quality=90)
    (IMG / "campus_summer.json").write_text(json.dumps({**{k: m3[k] for k in ("x_min", "y_min", "size", "res", "px")},
        "source": f"pan-sharpened: colors from {naip_layer} (NAIP 2024, summer), detail from campus3in (KyFromAbove 3-inch, leaf-off)",
        "shift_px": [sx, sy], "gain_smooth_px": GAIN_SMOOTH}, indent=1))
    # tests: colors stay NAIP's on average; detail actually added
    o = out[::7, ::7].astype(np.float32); u = (up[::7, ::7] * 255)
    print(f"mean color {o.reshape(-1, 3).mean(0).round(1)} vs NAIP {u.reshape(-1, 3).mean(0).round(1)}; "
          f"fine-detail energy x{np.abs(np.diff(lum(o), axis=1)).mean() / max(np.abs(np.diff(lum(u), axis=1)).mean(), 1e-6):.2f}")
    assert np.abs(o.reshape(-1, 3).mean(0) - u.reshape(-1, 3).mean(0)).max() < 12, "colors drifted from NAIP"


if __name__ == "__main__":
    main()
