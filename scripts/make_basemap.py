"""Flat vector data for the basemap selector (Base Map, Perspective View, Grayscale).

Takes the local-metre layers in data/processed/full (OpenStreetMap + Overture) and writes compact
web/data/vector.json plus the selector thumbnails.

    python scripts/make_basemap.py
"""
import json

from PIL import Image, ImageDraw
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from common import DATA

SRC = DATA / "processed" / "full"
OUT = DATA.parent / "web" / "data" / "vector.json"
HALF = 2600.0          # metres around the anchor: campus, downtown and the river


def load(name):
    for f in json.loads((SRC / f"{name}.geojson").read_text(encoding="utf-8"))["features"]:
        yield shape(f["geometry"]), f["properties"]


def near(g):
    x0, y0, x1, y1 = g.bounds
    return x1 > -HALF and x0 < HALF and y1 > -HALF and y0 < HALF


def pts(coords):
    return [[round(x, 1), round(y, 1)] for x, y in coords]


def rings(g, tol=0.4):
    """A polygon (or multipolygon) as lists of rings, outer ring first."""
    g = g.simplify(tol)
    polys = getattr(g, "geoms", [g])
    return [[pts(p.exterior.coords[:-1])] + [pts(i.coords[:-1]) for i in p.interiors]
            for p in polys if p.geom_type == "Polygon" and not p.is_empty]


def main():
    out = {"campus": [], "green": [], "water": [], "parking": [], "roads": [], "paths": [], "rail": [], "buildings": []}
    for name in ("campus", "green", "water", "parking"):
        for g, _ in load(name):
            if near(g):
                out[name] += rings(g, 1.0)
    for g, p in load("waterways"):
        if near(g) and p.get("waterway") == "river":
            out["water"] += rings(g.buffer(55, quad_segs=3), 3.0)
    for g, p in load("roads"):
        if near(g):
            out["roads"].append({"c": p["highway"], "n": p.get("name") or "", "p": pts(g.simplify(0.6).coords)})
    for g, _ in load("paths"):
        if near(g):
            out["paths"].append(pts(g.simplify(0.6).coords))
    for g, _ in load("railways"):
        if near(g):
            out["rail"].append(pts(g.simplify(1.0).coords))
    specs = json.loads((DATA.parent / "config" / "building_specs.json").read_text(encoding="utf-8"))
    lows = {w["osm_id"]: w for w in specs.get("_extras", {}).get("low_wings", [])}
    for g, p in load("buildings"):
        if near(g) and g.area > 25:
            h = round(p["roof_z"] - (p["ground_min"] + p["ground_max"]) / 2, 1)
            parts = [(g, h)]
            if w := lows.get(p["osm_id"]):
                low = unary_union([Polygon(a) for a in w["areas"]]).intersection(g)
                parts = [(g.difference(low), h), (low, w["height_m"])]
            for q, qh in parts:
                for r in rings(q, 0.5):
                    out["buildings"].append({"r": r, "h": max(3.0, qh), "k": 1 if p.get("on_campus") else 0})
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    thumbnails(out)
    print(f"basemap: {len(out['buildings'])} buildings, {len(out['roads'])} roads, {len(out['paths'])} paths, "
          f"{OUT.stat().st_size / 1e6:.1f} MB")


def thumbnails(out):
    """The small pictures in the selector: the same patch of campus in each style."""
    dst = OUT.parent / "basemaps"
    dst.mkdir(exist_ok=True)
    W, H, S = 288, 192, 1.25                      # 360 x 240 m around the middle of the north campus
    cx, cy = -60.0, 40.0
    px = lambda p, up=0: ((p[0] - cx) / S + W / 2, (cy - p[1]) / S + H / 2 - up)

    def draw(colors, tilt=0.0):
        im = Image.new("RGB", (W, H), colors["campus"])
        d = ImageDraw.Draw(im)
        for r in out["parking"]:
            d.polygon([px(p) for p in r[0]], fill=colors["parking"])
        for r in out["roads"]:
            d.line([px(p) for p in r["p"]], fill=colors["road"], width=int(8 / S), joint="curve")
        for p in out["paths"]:
            d.line([px(q) for q in p], fill=colors["road"], width=2)
        for b in sorted(out["buildings"], key=lambda b: -max(p[1] for p in b["r"][0])):
            ring, up = b["r"][0], b["h"] * tilt / S
            if tilt:
                for i, p in enumerate(ring):
                    q = ring[(i + 1) % len(ring)]
                    d.polygon([px(p), px(q), px(q, up), px(p, up)], fill=colors["wall"])
            d.polygon([px(p, up) for p in ring], fill=colors["roof"], outline=colors["wall"])
        return im

    color = {"campus": "#cbdabc", "parking": "#d9d9d9", "road": "#ffffff", "roof": "#1f6b45", "wall": "#154b31"}
    gray = {"campus": "#d2d2d2", "parking": "#c4c4c4", "road": "#ffffff", "roof": "#7a7a7a", "wall": "#565656"}
    draw(color).save(dst / "base.jpg", quality=85)
    draw(color, 0.9).save(dst / "persp.jpg", quality=85)
    draw(gray).save(dst / "gray.jpg", quality=85)

    meta = json.loads((DATA / "imagery" / "campus_summer.json").read_text())
    photo = Image.open(DATA / "imagery" / "campus_summer.jpg").convert("RGB")
    x0, y1 = meta.get("x_min", -780.0), meta.get("y_max", 500.0)
    cell = meta.get("cell") or (meta.get("x_max", 620.0) - x0) / photo.width
    box = ((cx - W * S / 2 - x0) / cell, (y1 - cy - H * S / 2) / cell, (cx + W * S / 2 - x0) / cell, (y1 - cy + H * S / 2) / cell)
    air = photo.crop(tuple(map(int, box))).resize((W, H), Image.LANCZOS)
    air.save(dst / "aerial.jpg", quality=85)
    tagged = air.copy()
    d = ImageDraw.Draw(tagged)
    for x, y in ((70, 60), (170, 110), (120, 150)):
        d.rounded_rectangle((x, y, x + 70, y + 20), 10, fill="#0f5a35", outline="#f2c230", width=3)
        d.line((x + 12, y + 10, x + 58, y + 10), fill="#ffffff", width=3)
    tagged.save(dst / "aerial-l.jpg", quality=85)
    Image.open(DATA.parent / "web" / "thumb.jpg").convert("RGB").resize((W, H), Image.LANCZOS).save(dst / "campus3d.jpg", quality=85)


if __name__ == "__main__":
    main()
