"""Stage 10a: measure the sun from the shadows already in the aerial photo.

The photo has shadows baked in, so Blender's sun must cast the same way or 3D shadows and photo
shadows disagree. For each trial sun (azimuth, elevation), every building's roof outline is moved
where its shadow would fall (h / tan(elevation), away from the sun) and the photo is read there,
skipping pixels on any building. The real sun is the trial whose shadow spots are darkest.
Uses buildings in the sharp layer with lidar heights 5-30 m and some open ground around them.

    python scripts/measure_sun.py --area bbox  ->  config/sun.json (+ data/preview/sun_fit.png)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import shape

from common import DATA, ROOT, bbox_tag

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()
    tag = bbox_tag(args.area)
    meta = json.loads((DATA / "imagery" / "sharp.json").read_text())
    img = np.asarray(Image.open(DATA / "imagery" / "sharp.jpg").convert("L"), np.float32) / 255
    res, x0, y1 = meta["res"], meta["x_min"], meta["y_min"] + meta["size"]
    H, W = img.shape

    feats = json.loads((DATA / "processed" / tag / "buildings.geojson").read_text(encoding="utf-8"))["features"]
    blds = [(shape(f["geometry"]), f["properties"]) for f in feats]
    # building mask on the photo grid (any pixel on a roof is never "shadow")
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    for g, _ in blds:
        d.polygon([((x - x0) / res, (y1 - y) / res) for x, y in g.exterior.coords], fill=1)
    on_bld = np.array(mask, bool)

    # sample points inside each chosen footprint (shrunk so we stay inside the roof outline)
    rng = np.random.default_rng(10)
    pts, hs = [], []
    for g, p in blds:
        h = p["height"]
        c = g.centroid
        if p.get("height_source") != "lidar" or not 5 <= h <= 30 or max(abs(c.x), abs(c.y)) > meta["size"] / 2 - 80:
            continue
        inner = g.buffer(-1.0)
        if inner.is_empty or inner.area < 40:
            continue
        minx, miny, maxx, maxy = inner.bounds
        px, py = rng.uniform(minx, maxx, 80), rng.uniform(miny, maxy, 80)
        ok = shapely.contains_xy(inner, px, py)
        if ok.sum() < 10:
            continue
        pts.append(np.column_stack([px[ok][:30], py[ok][:30]])); hs.append(h)
    print(f"using {len(pts)} buildings")

    def score(az, el):
        az, el = np.radians(az), np.radians(el)
        dx, dy = -np.sin(az), -np.cos(az)  # shadow falls away from the sun
        vals = []
        for P, h in zip(pts, hs):
            L = h / np.tan(el)
            for t in (0.55, 0.85):
                sx, sy = P[:, 0] + dx * L * t, P[:, 1] + dy * L * t
                c = ((sx - x0) / res).astype(int); r = ((y1 - sy) / res).astype(int)
                ok = (c >= 0) & (r >= 0) & (c < W) & (r < H)
                c, r = c[ok], r[ok]
                free = ~on_bld[r, c]
                vals.append(img[r[free], c[free]])
        v = np.concatenate(vals)
        return v.mean() if len(v) else 1.0

    azs, els = np.arange(0, 360, 5), np.arange(25, 80, 3)
    S = np.array([[score(a, e) for a in azs] for e in els])
    i, j = np.unravel_index(np.argmin(S), S.shape)
    # refine around the best cell
    azf, elf = np.arange(azs[j] - 5, azs[j] + 5.1, 1), np.arange(els[i] - 3, els[i] + 3.1, 1)
    F = np.array([[score(a, e) for a in azf] for e in elf])
    k, l = np.unravel_index(np.argmin(F), F.shape)
    az, el = float(azf[l] % 360), float(elf[k])
    contrast = float(np.median(S) - F.min())
    print(f"sun: azimuth {az:.0f} deg (from north, clockwise), elevation {el:.0f} deg; "
          f"shadow brightness {F.min():.3f} vs typical {np.median(S):.3f}")

    out = {"azimuth_deg": az, "elevation_deg": el, "method": "darkest predicted shadows in NAIP 2024 sharp layer",
           "buildings": len(pts), "contrast": round(contrast, 3)}
    (ROOT / "config" / "sun.json").write_text(json.dumps(out, indent=1))
    fig, ax = plt.subplots(figsize=(9, 4), dpi=110)
    im = ax.imshow(S, extent=(azs[0], azs[-1], els[-1], els[0]), aspect="auto", cmap="magma")
    ax.plot(az, el, "c*", ms=14); ax.set_xlabel("sun azimuth (deg)"); ax.set_ylabel("elevation (deg)")
    ax.set_title("mean photo brightness where shadows would fall (darkest = real sun)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(DATA / "preview" / "sun_fit.png")
    if contrast < 0.03:
        raise SystemExit("FAILED: no clear shadow minimum; sun estimate unreliable")
    print("wrote config/sun.json")


if __name__ == "__main__":
    main()
