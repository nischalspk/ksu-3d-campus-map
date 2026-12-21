"""Tone-map the Poly Haven HDRI to an 8-bit equirectangular JPEG for the browser viewer.

  blender --background --factory-startup --python-exit-code 1 --python scripts/blender/export_sky.py

Writes data/web/sky.jpg (4096 x 2048) and data/web/sky.json with sun_u, the image column (0..1 from
the left) where the sun is, so the viewer can turn the sky onto the measured sun azimuth.
"""
import json
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "assets" / "polyhaven" / "kloofendal_48d_partly_cloudy_puresky_4k.hdr"
OUT = ROOT / "data" / "web"
W, H = 4096, 2048


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.load(str(SRC))
    img.scale(W, H)
    px = np.empty(W * H * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(H, W, 4)[..., :3]           # row 0 = bottom of the image
    lum = px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    top = lum[H // 2:]                           # the sun is above the horizon
    col = np.convolve(top.max(axis=0), np.ones(9) / 9, mode="same")
    sun_u = float((np.argmax(col) + 0.5) / W)
    # exposure from the sky away from the sun, then a soft shoulder so the sun's glow doesn't clip hard
    expo = 0.55 / max(float(np.median(top)), 1e-4)
    x = px * expo
    x = x / (1.0 + 0.25 * x)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
    out = np.ones((H, W, 4), np.float32)
    out[..., :3] = np.clip(srgb, 0, 1)
    res = bpy.data.images.new("sky_ldr", W, H, alpha=False)
    res.pixels.foreach_set(out.ravel())
    res.filepath_raw = str(OUT / "sky.jpg")
    res.file_format = "JPEG"
    bpy.context.scene.render.image_settings.quality = 90
    res.save()
    (OUT / "sky.json").write_text(json.dumps({"sun_u": round(sun_u, 4), "source": SRC.name,
                                              "exposure": round(expo, 3)}, indent=1))
    print(f"sky.jpg {W}x{H}, sun at u = {sun_u:.3f}, exposure {expo:.2f}")


main()
