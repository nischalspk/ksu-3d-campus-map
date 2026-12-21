"""Ground surface map for the browser map: what each patch of campus ground is made of.

Classes (R channel of data/imagery/ground_classes.png):
  0 other  - unknown, under trees or roofs: the viewer keeps its photo-only look there
  1 grass
  2 asphalt - roads, parking, service drives
  3 concrete - sidewalks, footways, steps, unmapped light-grey paving
  4 brick  - paving stones / brick pavers (plazas)
G channel: the direction of the nearest walkway, 0..180 deg mapped to 1..255 (0 = none), so slab joints and
brick rows can follow the walk instead of the map grid.

Sources, all already in the project:
  * campus_summer.jpg (0.2 m, summer colors) for grass / grey / red-brown paving
  * OpenStreetMap roads, parking, paths (data/processed/full) with their surface tags
  * lidar DSM - DTM: anything over 2 m up (roofs, tree crowns) isn't classified from the photo
The photo has the last word on grass: an OSM line a meter off still can't pave a lawn. OSM wins over the
photo for paving (shadowed roads read as asphalt). Light grey off the map becomes concrete (unmapped
sidewalks, plazas); dark grey only near roads becomes asphalt (elsewhere it's mostly shade); red-brown only
near walkways becomes brick (elsewhere it's mostly clay or mulch).

Run: python classify_ground.py   ->  data/imagery/ground_classes.png + .json, data/preview/ground_classes.png
"""
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import shape

from build_meshes import PATH_W, ROAD_W
from common import DATA

RES = 0.4
OTHER, GRASS, ASPHALT, CONCRETE, BRICK = range(5)
PREVIEW = {OTHER: (20, 20, 20), GRASS: (90, 160, 70), ASPHALT: (90, 90, 140), CONCRETE: (225, 225, 210), BRICK: (220, 80, 40)}
PAVER_SURF = {"paving_stones", "sett", "brick", "bricks", "cobblestone", "unhewn_cobblestone"}
SOFT_SURF = {"dirt", "unpaved", "gravel", "ground", "grass", "fine_gravel", "compacted", "sand", "mud", "wood"}


def main():
    meta = json.loads((DATA / "imagery" / "campus_summer.json").read_text())
    x0, y0, size = meta["x_min"], meta["y_min"], meta["size"]
    n = int(round(size / RES))
    y1 = y0 + size
    s = n / size

    def px(coords):
        return [((x - x0) * s, (y1 - y) * s) for x, y in coords]

    # ---- photo: summer colors, reduced to the class grid
    Image.MAX_IMAGE_PIXELS = None
    photo = np.asarray(Image.open(DATA / "imagery" / "campus_summer.jpg").convert("RGB").resize((n, n), Image.BOX),
                       dtype=np.float32) / 255
    r, g, b = photo[..., 0], photo[..., 1], photo[..., 2]
    green = g - (r + b) / 2
    sat = photo.max(2) - photo.min(2)
    lum = photo.mean(2)

    # ---- lidar: height above ground, resampled onto the grid
    dsm_m = json.loads((DATA / "lidar" / "full_dsm.json").read_text())
    dsm = np.load(DATA / "lidar" / "full_dsm.npy")
    dtm = np.load(DATA / "lidar" / "full_dtm.npy")
    ndsm = dsm - dtm
    xs = x0 + (np.arange(n) + 0.5) / s
    ys = y1 - (np.arange(n) + 0.5) / s
    ci = np.clip(((xs - dsm_m["x_min"]) / dsm_m["res"]).astype(int), 0, ndsm.shape[1] - 1)
    ri = np.clip(((dsm_m["y_max"] - ys) / dsm_m["res"]).astype(int), 0, ndsm.shape[0] - 1)
    high = ndimage.binary_dilation(ndsm[np.ix_(ri, ci)] > 2.0, iterations=1)

    # ---- OSM: draw roads/parking (asphalt) and paths (by surface) as masks, plus walkway directions
    def load(name):
        p = DATA / "processed" / "full" / f"{name}.geojson"
        return [(shape(f["geometry"]), f["properties"]) for f in json.loads(p.read_text(encoding="utf-8"))["features"]]

    osm = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(osm)
    for gm, _ in load("parking"):
        for p in getattr(gm, "geoms", [gm]):
            d.polygon(px(p.exterior.coords), fill=ASPHALT)
            for h in p.interiors:
                d.polygon(px(h.coords), fill=0)
    ang = Image.new("L", (n, n), 0)
    da = ImageDraw.Draw(ang)
    near_walk = Image.new("L", (n, n), 0)
    dn = ImageDraw.Draw(near_walk)
    for gm, p in load("paths"):
        surf = p.get("surface", "")
        if surf in SOFT_SURF or p.get("bridge") not in (None, "no") or p.get("tunnel") not in (None, "no"):
            continue
        cls = BRICK if surf in PAVER_SURF else ASPHALT if surf == "asphalt" else CONCRETE
        w = PATH_W.get(p["highway"], 2.0)
        for l in getattr(gm, "geoms", [gm]):
            c = px(l.coords)
            d.line(c, fill=cls, width=max(1, int(w * s)), joint="curve")
            dn.line(c, fill=255, width=int(8 * s))
            for (ax, ay), (bx, by) in zip(c[:-1], c[1:]):
                deg = np.degrees(np.arctan2(-(by - ay), bx - ax)) % 180   # map angle, x east, y north
                da.line([(ax, ay), (bx, by)], fill=1 + int(round(deg / 180 * 254)), width=int(8 * s))
    # roads last: where a footpath crosses a road the ground is the road's asphalt (a crosswalk is paint)
    for gm, p in sorted(load("roads"), key=lambda t: ROAD_W.get(t[1]["highway"], 6)):
        if p.get("tunnel") not in (None, "no") or p.get("bridge") not in (None, "no"):
            continue
        for l in getattr(gm, "geoms", [gm]):
            d.line(px(l.coords), fill=ASPHALT, width=max(1, int(ROAD_W.get(p["highway"], 6) * s)), joint="curve")
    osm = np.asarray(osm)
    ang = np.asarray(ang)
    near_walk = np.asarray(near_walk) > 0
    near_road = ndimage.binary_dilation(osm == ASPHALT, iterations=int(8 / RES))

    # ---- decide
    cls = np.full((n, n), OTHER, np.uint8)
    grey = sat < 0.10
    # red-brown to sunlit pink (Cheaney Plaza's pavers are pale, median brightness 0.65)
    redbrown = (r - g > 0.06) & (r - b > 0.15) & (lum > 0.25) & (lum < 0.88)
    # grass: anything at ground level that isn't grey paving or white, down to the yellowed late-summer
    # lawns (a strict "green" test lost half of them); beds and bare patches come along, which is fine
    cls[(green > -0.01) & ~(grey & (lum > 0.45)) & (lum < 0.6) & ~high] = GRASS
    cls[grey & (lum > 0.50) & ~high] = CONCRETE
    cls[grey & (lum < 0.40) & near_road & ~high] = ASPHALT
    # brick: only broad red-brown patches of plaza size; strips under ~3 m wide go first (the summer
    # colors are warm, so plain sidewalks and mulch edges along walks pass the color test too)
    disk = np.hypot(*np.mgrid[-4:5, -4:5]) <= 4
    broad = ndimage.binary_opening(redbrown & near_walk & ~high, structure=disk)
    lab, nlab = ndimage.label(broad)
    if nlab:
        area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1)) * RES * RES
        # a plaza is wide as well as big: average width = area / longest side, at least 6 m (drops verges)
        span = np.array([max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * RES
                         for sl in ndimage.find_objects(lab)])
        big = np.zeros(nlab + 1, bool); big[1:] = (area >= 40) & (area / span >= 6)
    else:
        big, lab = np.zeros(1, bool), np.zeros_like(cls, dtype=int)
    paved = (osm > 0) & ~(green > 0.06)      # OSM paves, unless the photo is clearly green there
    cls[paved] = osm[paved]
    # a plaza seen in the photo beats the untagged footpaths drawn across it (they default to concrete);
    # roads still win
    plaza = big[lab] & (osm != ASPHALT)
    cls[plaza] = BRICK
    # smooth away single-pixel noise: each pixel takes the most common class around it (5 x 5 = 2 m)
    votes = np.stack([ndimage.uniform_filter((cls == k).astype(np.float32), 5) for k in range(5)])
    votes[OTHER] *= 0.9                      # ties go to a real surface
    cls = votes.argmax(0).astype(np.uint8)

    # walkway direction everywhere paving is, from the nearest drawn path segment
    has = ang > 0
    if has.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~has, return_indices=True)
        ang = ang[iy, ix]
    ang = np.where((cls == CONCRETE) | (cls == BRICK), ang, 0).astype(np.uint8)

    out = np.dstack([cls, ang, np.zeros_like(cls)])
    Image.fromarray(out).save(DATA / "imagery" / "ground_classes.png", optimize=True)
    (DATA / "imagery" / "ground_classes.json").write_text(json.dumps(
        {"x_min": x0, "y_min": y0, "size": size, "res": RES, "px": n,
         "classes": {"other": OTHER, "grass": GRASS, "asphalt": ASPHALT, "concrete": CONCRETE, "brick": BRICK},
         "angle": "G: 1 + round(deg / 180 * 254), map angle of the nearest walkway, 0 = none"}, indent=1))
    prev = np.zeros((n, n, 3), np.uint8)
    for k, c in PREVIEW.items():
        prev[cls == k] = c
    Image.fromarray(prev).resize((1750, 1750), Image.NEAREST).save(DATA / "preview" / "ground_classes.png")
    share = {name: float((cls == k).mean()) for name, k in
             (("other", OTHER), ("grass", GRASS), ("asphalt", ASPHALT), ("concrete", CONCRETE), ("brick", BRICK))}
    print(f"{n} x {n} px at {RES} m:", ", ".join(f"{k} {v:.1%}" for k, v in share.items()))
    # sanity: a campus has lots of grass and paving, and the OSM roads must come out as asphalt
    assert share["grass"] > 0.15 and share["asphalt"] > 0.05 and share["concrete"] > 0.02, share
    road_px = (osm == ASPHALT)
    assert (cls[road_px] == ASPHALT).mean() > 0.8, "roads lost to other classes"


if __name__ == "__main__":
    main()
