"""Seamless wall texture from the brick photo the user supplied (data/textures_user/brick_source.png).

Crops a square, cross-fades its edges so it tiles, scales it to 1024 px and writes the matching normal map
(from the brick's own brightness: mortar lines sink) and roughness map, plus brick_meta.json with the linear
mean colour that export_web.py divides out of the building colours.   python scripts/make_brick_texture.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "textures_user"
CLEAN = 0.5                       # 1 = the photo as it is, 0 = flat colour
TILE_M = 2.1                      # the photo's brick courses (~6 cm) put its 347 px height at about 2.1 m


def main():
    im = Image.open(D / "brick_source.png").convert("RGB")
    h = im.size[1]
    a = np.asarray(im.crop((0, 0, h, h)), np.float32)
    n = a.shape[0]
    r = np.roll(a, (n // 2, n // 2), axis=(0, 1))
    ramp = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / (0.22 * n), 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    m = (ramp[:, None] * ramp[None, :])[..., None]
    t = a * m + r * (1 - m)
    big = Image.fromarray(np.clip(t, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)
    big = big.filter(ImageFilter.UnsharpMask(radius=2, percent=70, threshold=2))
    # the official map shows clean, lightly drawn brick: keep the courses but pull the colours towards their mean
    f = np.asarray(big, np.float32)
    big = Image.fromarray(np.clip(f.mean((0, 1)) + (f - f.mean((0, 1))) * CLEAN, 0, 255).astype(np.uint8))
    big.save(D / "wall_brick_diff.jpg", quality=92)
    arr = np.asarray(big, np.float32) / 255
    lum = arr @ np.array([0.299, 0.587, 0.114], np.float32)
    hgt = np.asarray(Image.fromarray((lum * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), np.float32) / 255
    dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5
    s = 4.0
    nor = np.stack([-dx * s, dy * s, np.ones_like(dx)], -1)
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True)
    Image.fromarray(((nor * 0.5 + 0.5) * 255).astype(np.uint8)).save(D / "wall_brick_nor_gl.jpg", quality=92)
    ln = (lum - lum.min()) / max(lum.max() - lum.min(), 1e-6)
    Image.fromarray(((0.95 - 0.2 * ln) * 255).astype(np.uint8), "L").save(D / "wall_brick_rough.jpg", quality=92)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    mean = lin.reshape(-1, 3).mean(0)
    json.dump({"tile_m": TILE_M, "mean": [round(float(v), 4) for v in mean]}, open(D / "brick_meta.json", "w"))
    print("linear mean", mean)


if __name__ == "__main__":
    main()
