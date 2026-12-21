"""Stage 7 prep: the flat-color ground texture that covers the terrain until the aerial photo
arrives in stage 8. Green areas, water, parking and every road (outer roads exist only here)
are painted at --res meters per pixel over exactly the DEM's extent, so terrain UVs are simply
u = (x - x_min) / (x_max - x_min), v = (y - y_min) / (y_max - y_min).

    python scripts/paint_ground.py --area bbox --res 1.0  ->  data/textures/ground_flat_<tag>.png
"""
import argparse
import json

from PIL import Image, ImageDraw
from shapely.geometry import shape

from build_meshes import PATH_W, ROAD_W
from common import DATA, bbox_tag

PROC = DATA / "processed"
BASE = (176, 178, 140)
GREEN = {"natural=wood": (78, 112, 62), "landuse=forest": (78, 112, 62), "natural=scrub": (120, 138, 82),
         "landuse=cemetery": (140, 160, 110), "leisure=pitch": (112, 160, 84), "leisure=track": (176, 96, 76),
         "leisure=golf_course": (122, 168, 90), "landuse=farmland": (190, 186, 130)}
GREEN_DEFAULT = (128, 160, 96)
WATER = (58, 92, 120)
PARKING = (150, 150, 146)
ROAD = (82, 82, 86)
PATH = (196, 182, 150)
RAIL = (110, 96, 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    ap.add_argument("--res", type=float, default=1.0)
    args = ap.parse_args()
    tag = bbox_tag(args.area)
    m = json.loads((DATA / "dem" / f"dem_{tag}.json").read_text())
    x0, x1, y0, y1 = m["x_min"], m["x_max"], m["y_min"], m["y_max"]
    W, H = int(round((x1 - x0) / args.res)), int(round((y1 - y0) / args.res))
    sx, sy = W / (x1 - x0), H / (y1 - y0)

    def px(coords):
        return [((x - x0) * sx, (y1 - y) * sy) for x, y in coords]

    def load(name):
        p = PROC / tag / f"{name}.geojson"
        return [(shape(f["geometry"]), f["properties"]) for f in json.loads(p.read_text(encoding="utf-8"))["features"]]

    img = Image.new("RGB", (W, H), BASE)
    d = ImageDraw.Draw(img)

    def fill(g, color):
        for p in getattr(g, "geoms", [g]):
            if p.geom_type != "Polygon":
                continue
            d.polygon(px(p.exterior.coords), fill=color)
            for hole in p.interiors:
                d.polygon(px(hole.coords), fill=BASE)

    # big, soft areas first, so small hard ones paint over them
    for g, p in sorted(load("green"), key=lambda t: -t[0].area):
        fill(g, GREEN.get(p["kind"], GREEN_DEFAULT))
    for g, _ in load("parking"):
        fill(g, PARKING)
    for g, _ in load("water"):
        fill(g, WATER)
    for g, p in load("waterways"):
        w = {"river": 30, "stream": 3, "canal": 6}.get(p["waterway"], 2)
        for l in getattr(g, "geoms", [g]):
            d.line(px(l.coords), fill=WATER, width=max(1, int(w * sx)), joint="curve")
    for g, _ in load("railways"):
        for l in getattr(g, "geoms", [g]):
            d.line(px(l.coords), fill=RAIL, width=max(1, int(3 * sx)))
    for g, p in load("paths"):
        for l in getattr(g, "geoms", [g]):
            d.line(px(l.coords), fill=PATH, width=max(1, int(PATH_W.get(p["highway"], 2) * sx)), joint="curve")
    for g, p in sorted(load("roads"), key=lambda t: ROAD_W.get(t[1]["highway"], 6)):
        if p.get("tunnel") not in (None, "no"):
            continue
        for l in getattr(g, "geoms", [g]):
            d.line(px(l.coords), fill=ROAD, width=max(1, int(ROAD_W.get(p["highway"], 6) * sx)), joint="curve")

    out = DATA / "textures" / f"ground_flat_{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, optimize=True)
    print(f"wrote {out} {W}x{H} px at {args.res} m/px")


if __name__ == "__main__":
    main()
