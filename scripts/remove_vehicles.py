"""Clean parked and driving cars out of the campus ground photo, everywhere inside the KSU boundary.

The 3-inch aerial photo has every car, its shadow and the painted stall lines. Inside the boundary:
  * parking lots and service drives (OpenStreetMap, minus buildings and grass islands): everything that isn't bare
    asphalt (cars, their shadows, stall lines) is replaced;
  * every other road: only car-sized dark/bright blobs are replaced, so lane lines, crosswalks and tree shadows stay.
A replaced pixel gets the smoothed colour of the bare asphalt around it, plus brightness variation at the same
scales and strength as that asphalt (measured from it), and grain taken from real asphalt pixels, so the patch has
the surrounding texture instead of looking airbrushed. Everything else is left untouched.

    python scripts/remove_vehicles.py           # data/imagery/campus_summer.jpg  (the original is kept as *_raw.jpg)
    python scripts/remove_vehicles.py --restore # put the original back
"""
import argparse
import os
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (binary_closing, binary_dilation, binary_opening, gaussian_filter, generate_binary_structure, iterate_structure, label)
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from common import DATA, ROOT

Image.MAX_IMAGE_PIXELS = None
IMG = DATA / "imagery"
SRC, RAW = IMG / "campus_summer.jpg", IMG / "campus_summer_raw.jpg"
SIGMA = 16          # px (0.2 m): the smooth pavement colour is averaged over a few metres of bare asphalt
TOL = 16            # brightness difference from the local pavement that still counts as bare asphalt
GROW = 2.5          # metres the lots are grown by, to catch cars parked over the edge
AISLE = 3.5         # metres each side of a service road counted as pavement
ROAD_PAD = 1.0      # metres added to each side of the other roads
BRIGHT = 185        # areas brighter than this (median) are concrete: only car-sized blobs are replaced
BLD_BUF = 2.0       # metres kept clear around buildings (roofs lean in the photo)
# paved lots missing from OpenStreetMap and the ground classes (local metres): cars are cleaned from these like from mapped lots
EXTRA_LOTS = {
    "The Halls lot": [(287, -250), (296, -244), (336, -240), (338, -262), (326, -275), (308, -278), (292, -272), (286, -262)],
    "Aquaculture lab lot": [(160, -676), (172, -680), (190, -694), (200, -704), (198, -716), (184, -722), (166, -714), (156, -698)],
}
CELL, PAD = 500, 80  # processing tiles, px
LOT_M2 = 3000       # largest blob replaced on light concrete (rows of cars joined by stall lines)
CAR_M2 = (2.5, 32)  # a road blob counts as a car when its area is in this range (m2)


def raster(polys, px, n):
    m = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(m)
    for g in polys:
        for poly in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            d.polygon([px(p) for p in poly.exterior.coords], fill=255)
            for h in poly.interiors:
                d.polygon([px(p) for p in h.coords], fill=0)
    return np.asarray(m) > 127


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--restore", action="store_true"); a = ap.parse_args()
    if a.restore:
        shutil.copy(RAW, SRC); print("restored", SRC); return
    if not RAW.exists():
        shutil.copy(SRC, RAW)
    meta = json.loads((IMG / "campus_summer.json").read_text())
    x0, y0, res, n = meta["x_min"], meta["y_min"], meta["res"], meta["px"]
    top = y0 + n * res
    px = lambda p: ((p[0] - x0) / res, (top - p[1]) / res)
    img = np.asarray(Image.open(RAW).convert("RGB")).astype(np.float32)
    boundary = unary_union([Polygon(r) for r in json.loads((ROOT / "web" / "data" / "boundary.json").read_text(encoding="utf-8"))["rings"]])
    proc = DATA / "processed" / "full"
    blds = unary_union([shape(f["geometry"]) for f in json.loads((proc / "buildings.geojson").read_text(encoding="utf-8"))["features"]]).buffer(BLD_BUF)
    from build_meshes import ROAD_W
    lots, roads = [], []
    for f in json.loads((proc / "parking.geojson").read_text(encoding="utf-8"))["features"]:
        g = shape(f["geometry"])
        if g.intersects(boundary):
            lots.append(g.buffer(GROW))
    for f in json.loads((proc / "roads.geojson").read_text(encoding="utf-8"))["features"]:
        hw = f["properties"].get("highway")
        g = shape(f["geometry"]).intersection(boundary)
        if g.is_empty:
            continue
        (lots if hw == "service" else roads).append(g.buffer(AISLE if hw == "service" else ROAD_W.get(hw, 6) / 2 + ROAD_PAD))
    lot_u = unary_union(lots).difference(blds)
    road_u = unary_union(roads).difference(blds).difference(lot_u)
    M_lot, M_road = raster([lot_u], px, n), raster([road_u], px, n)
    # paving OpenStreetMap doesn't know (gravel and concrete lots, farm and yard drives), from the ground classes (0.4 m)
    gc = np.asarray(Image.open(IMG / "ground_classes.png"))[..., 0]
    gres = json.loads((IMG / "ground_classes.json").read_text())["res"]
    cls = np.isin(gc, (2, 3))
    bnd = raster([boundary.buffer(0)], px, n)[::2, ::2][:cls.shape[0], :cls.shape[1]]
    known = (M_lot | M_road)[::2, ::2][:cls.shape[0], :cls.shape[1]]
    bl = raster([blds], px, n)[::2, ::2][:cls.shape[0], :cls.shape[1]]
    cls &= bnd & ~known & ~bl
    clsc = binary_closing(cls, iterations=8) & bnd & ~known & ~bl          # cars are holes in the class map: close them up
    wide = binary_opening(clsc, structure=iterate_structure(generate_binary_structure(2, 1), 12))   # 10 m wide: a lot, not a sidewalk or shoulder
    lab2, k2 = label(wide)
    area2 = np.bincount(lab2.ravel())[1:] * gres * gres if k2 else np.array([])
    big = np.isin(lab2, np.flatnonzero(area2 > 200) + 1)
    big = binary_dilation(big, iterations=3) & clsc              # unmapped lots, whole (cars were holes in the class map)
    up = lambda a: np.kron(a, np.ones((2, 2), bool))[:n, :n]
    pad_to = lambda a: np.pad(a, ((0, n - a.shape[0]), (0, n - a.shape[1])))
    M_ulot = pad_to(up(big)) | raster([Polygon(v).difference(blds) for v in EXTRA_LOTS.values()], px, n)
    M_road |= pad_to(up(cls | big)) | M_ulot
    M_road &= ~M_lot
    pave = M_lot | M_road
    print("lot pavement %.1f ha, road pavement %.1f ha" % (M_lot.sum() * res * res / 1e4, M_road.sum() * res * res / 1e4))
    # the pavement's own brightness, tracked over the whole campus at 4x coarser pixels so tiles agree at their edges
    ds = 4
    m = n // ds
    lum_d = (img[:m * ds, :m * ds] @ np.array([0.299, 0.587, 0.114], np.float32)).reshape(m, ds, m, ds).mean((1, 3))
    chr_d = (img[:m * ds, :m * ds].max(-1) - img[:m * ds, :m * ds].min(-1)).reshape(m, ds, m, ds).mean((1, 3))
    pv_d = pave[:m * ds, :m * ds].reshape(m, ds, m, ds).mean((1, 3)) > 0.5
    wp = pv_d.astype(np.float32)
    ref_d = (gaussian_filter(lum_d * wp, 12) / np.maximum(gaussian_filter(wp, 12), 1e-3)).astype(np.float32)   # local pavement tone, concrete or asphalt
    for sg, tol in ((10, 40), (8, 24), (6, TOL), (5, TOL)):      # then only bare pavement, so cars drop out of the average
        valid = pv_d & (chr_d < 30) & (np.abs(lum_d - ref_d) < tol)
        wv = valid.astype(np.float32); dn = gaussian_filter(wv, sg)
        ref_d = np.where(dn > 0.02, gaussian_filter(lum_d * wv, sg) / np.maximum(dn, 1e-3), ref_d).astype(np.float32)
    REF = np.asarray(Image.fromarray(ref_d).resize((m * ds, m * ds), Image.BILINEAR))
    del lum_d, chr_d
    rng = np.random.default_rng(7)
    out = img.copy(); total = 0
    disk = iterate_structure(generate_binary_structure(2, 1), 4)
    disk3 = iterate_structure(generate_binary_structure(2, 1), 2)      # lots: smaller cars and no lane lines to protect
    for r in range(0, n, CELL):
        for c in range(0, n, CELL):
            if not pave[r:r + CELL, c:c + CELL].any():
                continue
            r0, r1, c0, c1 = max(r - PAD, 0), min(r + CELL + PAD, n), max(c - PAD, 0), min(c + CELL + PAD, n)
            crop = img[r0:r1, c0:c1]
            lum = crop @ np.array([0.299, 0.587, 0.114], np.float32)
            chroma = crop.max(-1) - crop.min(-1)
            veg = (crop[..., 1] > crop[..., 0] * 0.97) & (crop[..., 1] > crop[..., 2] + 8) & (chroma > 14) & (lum < 150)
            ul = M_ulot[r0:r1, c0:c1] & ~veg
            pv, lt, rd = pave[r0:r1, c0:c1] & ~veg, M_lot[r0:r1, c0:c1] & ~veg, M_road[r0:r1, c0:c1] & ~veg
            if pv.sum() < 300:
                continue
            ref = np.pad(REF, ((0, max(n - REF.shape[0], 0)), (0, max(n - REF.shape[1], 0))), mode="edge")[r0:r1, c0:c1]
            bright = ref > BRIGHT                                         # light concrete: cars only, tiles and joints stay
            lb = lt & bright
            rd = rd | lb
            lt = lt & ~bright
            ok = pv & (chroma < 30)
            asphalt = ok & (np.abs(lum - ref) < TOL)                      # bare pavement
            if os.environ.get("VDEBUG"):
                qx, qy = map(float, os.environ["VDEBUG"].split(","))
                qc, qr = int((qx - x0) / res), int((top - qy) / res)
                if r0 <= qr < r1 and c0 <= qc < c1:
                    i, j = qr - r0, qc - c0
                    print("tile", r, c, "px", i, j, "lum", lum[i, j], "ref", ref[i, j], "pv", pv[i, j], "lt", lt[i, j], "rd", rd[i, j], "veg", veg[i, j], "chroma", chroma[i, j], "asph", asphalt[i, j])
            non = pv & ~asphalt
            blob = np.zeros_like(non)
            for zone, hi, st in ((rd & ~lb & ~ul, CAR_M2[1], disk), ((lb | ul) & rd, LOT_M2, disk3)):   # on light concrete, cars touch through stall lines
                lab, k = label(binary_opening(non & zone, structure=st))     # lane lines are too thin to survive this
                if k:
                    area = np.bincount(lab.ravel())[1:] * res * res
                    blob |= np.isin(lab, np.flatnonzero((area >= CAR_M2[0]) & (area <= hi)) + 1)
            car = binary_dilation((non & lt) | blob, iterations=3) & (lt | rd) & pv
            if not car.any():
                continue
            w = asphalt.astype(np.float32)
            den = gaussian_filter(w, SIGMA)[..., None]
            num = np.stack([gaussian_filter(crop[..., k2] * w, SIGMA) for k2 in range(3)], -1)
            fill = np.median(crop[pv], axis=0)
            clean = np.where(den > 0.04, num / np.maximum(den, 1e-3), fill)
            # texture: brightness variation of the real asphalt at mid scales (measured), plus its own fine grain
            dl = (gaussian_filter(lum * w, 3) / np.maximum(gaussian_filter(w, 3), 1e-3)
                  - gaussian_filter(lum * w, 14) / np.maximum(gaussian_filter(w, 14), 1e-3))
            mid_sd = float(dl[asphalt].std()) if asphalt.sum() > 500 else 2.0
            mid = gaussian_filter(rng.normal(0, 1, lum.shape), 3.0); mid *= mid_sd / max(mid.std(), 1e-3)
            hp = (crop - np.stack([gaussian_filter(crop[..., k2] * w, 1.2) / np.maximum(gaussian_filter(w, 1.2), 1e-3) for k2 in range(3)], -1))
            pool = hp[asphalt]
            grain = pool[rng.integers(0, len(pool), lum.shape)] if len(pool) > 500 else rng.normal(0, 3, crop.shape)
            grain = np.stack([gaussian_filter(grain[..., k2], 0.6) for k2 in range(3)], -1) * 1.15
            new = np.clip(clean + mid[..., None] + grain, 0, 255)
            soft = gaussian_filter(car.astype(np.float32), 1.2)[..., None]
            core = np.zeros(lum.shape, bool); core[r - r0:r - r0 + CELL, c - c0:c - c0 + CELL] = True
            soft = soft * core[..., None] * (lt | rd)[..., None]
            out[r0:r1, c0:c1] = out[r0:r1, c0:c1] * (1 - soft) + new * soft
            total += int((car & core).sum())
    Image.fromarray(out.round().astype(np.uint8)).save(SRC, quality=93)
    print(f"{total * res * res:.0f} m2 of cars, shadows and lines cleaned -> {SRC}")


if __name__ == "__main__":
    main()
