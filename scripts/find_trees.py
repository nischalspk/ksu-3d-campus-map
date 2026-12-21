"""Stage 8b: find real trees and replace the rule-based ones.

The guide found canopy by color in the sharp photo. Kentucky also has first-return lidar, so
here canopy = something standing >= 3 m above bare ground (DSM - DTM), that is green in the
summer NAIP photo (or >= 14 m, where only a shaded crown is that tall and not green), and is
not a building or water. Thin things (power lines, poles) are removed with a 3x3 opening.
Each treetop is a local maximum of that height within 3 m; the tree's scale comes from the
measured height, so tall oaks stay tall.

    python scripts/find_trees.py --area bbox
Output: data/props/<tag>/trees.npy (replaces stage 7's), rows (x, y, z - z0, scale, rot)
        data/preview/canopy_<tag>.png (photo with canopy and treetops over the campus core)
"""
import argparse
import json

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw
from shapely.geometry import shape

from common import DATA, bbox_tag
from process_buildings import Ground

Image.MAX_IMAGE_PIXELS = None
PROC = DATA / "processed"
TREE_MODEL_H = 8.6  # height of the asset tree at scale 1 (stage 7)
MIN_H, TOP_MIN_H, TOP_R = 3.0, 4.0, 3


def rasterize(geoms, x0, y1, W, H, buffer=0.0):
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    for g in geoms:
        g = g.buffer(buffer) if buffer else g
        for p in getattr(g, "geoms", [g]):
            if p.geom_type != "Polygon":
                continue
            d.polygon([(x - x0, y1 - y) for x, y in p.exterior.coords], fill=1)
            for h in p.interiors:
                d.polygon([(x - x0, y1 - y) for x, y in h.coords], fill=0)
    return np.array(img, bool)


def shift_reduce(a, r, fn):
    """Min/max over a (2r+1)^2 window, same shape (edges padded)."""
    p = np.pad(a, r, mode="edge")
    return fn(sliding_window_view(p, (2 * r + 1, 2 * r + 1)), axis=(-2, -1))


def sample_photo(X, Y):
    """RGB at local points from the sharp layer, falling back to medium outside it."""
    rgb = np.zeros(X.shape + (3,), np.float32)
    done = np.zeros(X.shape, bool)
    for name in ("sharp", "medium"):
        m = json.loads((DATA / "imagery" / f"{name}.json").read_text())
        img = np.asarray(Image.open(DATA / "imagery" / f"{name}.jpg"))
        c = ((X - m["x_min"]) / m["res"]).astype(int)
        r = ((m["y_min"] + m["size"] - Y) / m["res"]).astype(int)
        ok = ~done & (c >= 0) & (r >= 0) & (c < img.shape[1]) & (r < img.shape[0])
        rgb[ok] = img[r[ok], c[ok]] / 255.0
        done |= ok
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()
    tag = bbox_tag(args.area)
    lid = DATA / "lidar"
    meta = json.loads((lid / f"{tag}_dsm.json").read_text())
    dsm, dtm = np.load(lid / f"{tag}_dsm.npy"), np.load(lid / f"{tag}_dtm.npy")
    ndsm = np.nan_to_num(dsm - dtm, nan=0.0)
    H, W = ndsm.shape
    x0, y1 = meta["x_min"], meta["y_max"]
    X, Y = np.meshgrid(x0 + 0.5 + np.arange(W), y1 - 0.5 - np.arange(H))

    load = lambda n: [shape(f["geometry"]) for f in json.loads((PROC / tag / f"{n}.geojson").read_text(encoding="utf-8"))["features"]]
    bld = rasterize(load("buildings"), x0, y1, W, H, buffer=1.5)
    wet = rasterize(load("water"), x0, y1, W, H)

    rgb = sample_photo(X, Y)
    exg = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
    canopy = (ndsm >= MIN_H) & ~bld & ~wet & ((exg > 0.03) | (ndsm >= 14))
    canopy = shift_reduce(shift_reduce(canopy, 1, np.min), 1, np.max)  # opening: drop wires and poles

    rng = np.random.default_rng(8)
    hcan = np.where(canopy, ndsm + rng.uniform(0, 1e-3, ndsm.shape), 0)
    tops = canopy & (hcan >= TOP_MIN_H) & (hcan == shift_reduce(hcan, TOP_R, np.max))
    r, c = np.nonzero(tops)
    xs, ys, hs = X[r, c], Y[r, c], ndsm[r, c]

    ground = Ground(tag)
    z0 = json.loads((DATA / "mesh" / tag / "manifest.json").read_text())["z0"]
    scale = np.clip(hs / TREE_MODEL_H, 0.45, 3.2)
    trees = np.column_stack([xs, ys, ground.at(xs, ys) - z0, scale, rng.uniform(0, 2 * np.pi, len(xs))]).astype(np.float32)
    # the lidar sees the heating plant smokestack as a very tall tree: drop anything standing on it.
    # (Filtered after the random draws, so every other tree keeps its rotation.)
    extras = json.loads((DATA.parent / "config" / "building_specs.json").read_text(encoding="utf-8")).get("_extras", {})
    if st := extras.get("smokestack"):
        trees = trees[np.hypot(trees[:, 0] - st["xy"][0], trees[:, 1] - st["xy"][1]) > st["radius_base_m"] + 3]
    for gone in extras.get("removed_trees", []):      # trees the lidar shows that are not there today
        trees = trees[np.hypot(trees[:, 0] - gone["xy"][0], trees[:, 1] - gone["xy"][1]) > 4]
    for name in ("young", "amph", "spring"):                   # nor on the statue's terraces or the amphitheater
        if ex := extras.get(name):
            from shapely import Polygon, contains_xy
            trees = trees[~contains_xy(Polygon(ex["clear"]), trees[:, 0], trees[:, 1])]
    for ring in [r for k in ("aquasite", "ballpark") for r in extras.get(k, {}).get("clears", [])]:   # small roofs, ponds, nets
        from shapely import Polygon, contains_xy
        trees = trees[~contains_xy(Polygon(ring), trees[:, 0], trees[:, 1])]
    if sw := extras.get("skywalk"):     # the lidar also takes the pedestrian walkway for treetops
        ways = {f["properties"]["osm_id"]: f["geometry"]["coordinates"]
                for f in json.loads((DATA / "processed" / tag / "paths.geojson").read_text(encoding="utf-8"))["features"]}
        for line in [sw["span"], *(ways[i] for i in sw["walks"]), *sw["stairs"]]:
            pts = np.array([c[:2] for c in line], float)
            for p0, p1 in zip(pts[:-1], pts[1:]):
                d = p1 - p0
                u = np.clip(((trees[:, :2] - p0) @ d) / (d @ d), 0, 1)
                trees = trees[np.hypot(*(trees[:, :2] - p0 - u[:, None] * d).T) > 3]
    out = DATA / "props" / tag / "trees.npy"
    np.save(out, trees)

    print(f"lidar grid {W}x{H} at 1 m; canopy {100 * canopy.mean():.1f}% of the box "
          f"({canopy.sum() / 1e4:.0f} ha); treetops {len(trees):,}")
    print(f"tree heights: median {np.median(hs):.1f} m, p90 {np.percentile(hs, 90):.1f} m, max {hs.max():.1f} m")
    if bld[r, c].any() or wet[r, c].any():
        raise SystemExit("FAILED: a treetop is on a building or water")
    print("all tree checks passed ->", out)

    # preview: campus core photo with canopy tinted and treetops dotted
    k = (np.abs(X[0] - 0) < 400).nonzero()[0], (np.abs(Y[:, 0] - 100) < 300).nonzero()[0]
    cs, rs = slice(k[0][0], k[0][-1]), slice(k[1][0], k[1][-1])
    view = (rgb[rs, cs] * 255).astype(np.uint8)
    tint = view.copy(); tint[canopy[rs, cs]] = (0.5 * tint[canopy[rs, cs]] + [0, 110, 0]).astype(np.uint8)
    im = Image.fromarray(tint).resize((view.shape[1] * 2, view.shape[0] * 2))
    d = ImageDraw.Draw(im)
    for rr, cc in zip(r, c):
        if rs.start <= rr < rs.stop and cs.start <= cc < cs.stop:
            px, py = 2 * (cc - cs.start), 2 * (rr - rs.start)
            d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 220, 0))
    pv = DATA / "preview" / f"canopy_{tag}.png"
    im.save(pv)
    print("preview", pv)


if __name__ == "__main__":
    main()
