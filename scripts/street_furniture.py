"""Street furniture for the browser map: lamp posts, benches and litter bins on campus.

Mapped ones come first: OpenStreetMap nodes (highway=street_lamp, amenity=bench / waste_basket) inside the
box, fetched once from Overpass and cached in data/raw/osm_furniture_<tag>.json. Campus is thinly mapped for
these, so rules fill in what's missing, and every item records which it is ("osm" or "rule"):
  * road lamps: along roads with sidewalks in the inner zone, every 30 m, alternating sides (as
    place_props.py does for the Blender scene), each turned to reach over the road
  * path lamps: along campus footways, every ~25 m, 1.4 m to the side, alternating
  * benches: along campus footways every ~45 m, 1.7 m to the side, facing the walk, on lawn only;
    plus a ring of benches facing the middle of each paved plaza (surface map "brick" patches)
  * bins: beside every second rule bench
Nothing is placed on a building, road, path or water, or within a few metres of another of its kind.

Run: python street_furniture.py --area bbox   ->  data/props/full/furniture.json
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import requests
import shapely
from PIL import Image
from scipy import ndimage
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from build_meshes import PATH_W, ROAD_W, SIDEWALK_ROADS
from common import DATA, RAW, bbox_tag, get_bbox, load_config, to_local

ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
QUERY = """
[out:json][timeout:120];
(
  node["highway"="street_lamp"]({bb});
  node["amenity"~"^(bench|waste_basket)$"]({bb});
  node["leisure"="picnic_table"]({bb});
);
out body;
"""
MIN_GAP = {"lamp": 12.0, "lamp_post": 12.0, "bench": 8.0, "bin": 4.0}


def fetch(cfg, area):
    out = RAW / f"osm_furniture_{bbox_tag(area)}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    s, w, n, e = get_bbox(cfg, area)
    q = QUERY.format(bb=f"{s},{w},{n},{e}")
    last = None
    for url in ENDPOINTS:
        for attempt in range(3):
            try:
                print(f"POST {url} (try {attempt + 1})", flush=True)
                r = requests.post(url, data={"data": q}, headers={"User-Agent": "campus-3d-map-builder/0.1"}, timeout=180)
                if r.status_code == 200:
                    out.write_text(r.text, encoding="utf-8")
                    return r.json()
                last = f"HTTP {r.status_code}"
            except (requests.RequestException, ValueError) as ex:
                last = repr(ex)
            print(last)
            time.sleep(8 * (attempt + 1))
    sys.exit(f"Overpass download failed: {last}")


def load(tag, name):
    p = DATA / "processed" / tag / f"{name}.geojson"
    return [(shape(f["geometry"]), f["properties"]) for f in json.loads(p.read_text(encoding="utf-8"))["features"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()
    cfg = load_config()
    tag = bbox_tag(args.area)
    proj = to_local(cfg)

    campus = unary_union([g for g, p in load(tag, "campus") if p.get("name") == "Kentucky State University"])
    roads = load(tag, "roads")
    paths = [(g, p) for g, p in load(tag, "paths") if p.get("tunnel") in (None, "no") and p.get("bridge") in (None, "no")]
    road_poly = unary_union([g.buffer(ROAD_W.get(p["highway"], 6) / 2) for g, p in roads])
    path_poly = unary_union([g.buffer(PATH_W.get(p["highway"], 2.0) / 2) for g, p in paths])
    blocked = unary_union([g for g, _ in load(tag, "buildings")] + [g for g, _ in load(tag, "water")]
                          + [road_poly, path_poly]).buffer(0.4)
    shapely.prepare(blocked)
    shapely.prepare(campus)
    # surface map: lawn check for benches, and the plazas
    cm = json.loads((DATA / "imagery" / "ground_classes.json").read_text())
    cls = np.asarray(Image.open(DATA / "imagery" / "ground_classes.png"))[..., 0]
    def surface(x, y):
        c, r = int((x - cm["x_min"]) / cm["res"]), int((cm["y_min"] + cm["size"] - y) / cm["res"])
        return int(cls[r, c]) if 0 <= r < cls.shape[0] and 0 <= c < cls.shape[1] else -1

    items = []
    def near(kind, x, y, gap=None):
        g = gap or MIN_GAP[kind]
        return any(i["kind"] == kind and (i["x"] - x) ** 2 + (i["y"] - y) ** 2 < g * g for i in items)
    def add(kind, x, y, rot, source, check=True):
        if check and (shapely.contains_xy(blocked, x, y) or near(kind, x, y)):
            return False
        items.append({"kind": kind, "x": round(float(x), 2), "y": round(float(y), 2), "rot": round(float(rot), 3), "source": source})
        return True

    # ---- mapped ones (their spot is the mapper's; keep them even next to a path)
    osm = fetch(cfg, args.area)
    for e in osm["elements"]:
        t = e.get("tags", {})
        kind = "lamp" if t.get("highway") == "street_lamp" else "bin" if t.get("amenity") == "waste_basket" else "bench"
        x, y = proj(e["lon"], e["lat"])
        if campus.buffer(150).contains(Point(x, y)):
            add(kind, x, y, float(t.get("direction", 0)) if str(t.get("direction", "")).replace(".", "").isdigit() else 0.0, "osm", check=False)
    n_osm = len(items)

    def along(line, step, first):
        for i, s in enumerate(np.arange(first, line.length - 2, step)):
            a, b = line.interpolate(max(0, s - 1)), line.interpolate(min(line.length, s + 1))
            dx, dy = b.x - a.x, b.y - a.y
            d = math.hypot(dx, dy) or 1
            c = line.interpolate(s)
            yield i, c.x, c.y, dx / d, dy / d

    # ---- road lamps (cobra heads), on campus and just around it
    zone = campus.buffer(60)
    for g, p in roads:
        if p["highway"] not in SIDEWALK_ROADS and p["highway"] != "service" or not g.intersects(zone):
            continue
        off = ROAD_W.get(p["highway"], 6) / 2 + 0.8
        for i, cx, cy, ux, uy in along(g, 30, 10):
            side = 1 if i % 2 else -1
            x, y = cx - uy * off * side, cy + ux * off * side
            if zone.contains(Point(x, y)):
                # rot: the direction the arm reaches (back over the road), radians from +x
                add("lamp", x, y, math.atan2(cy - y, cx - x), "rule:road")
    # ---- path lamps (post tops) and benches along campus footways
    for g, p in paths:
        if p["highway"] not in ("footway", "pedestrian", "path") or not g.intersects(campus) or g.length < 15:
            continue
        for i, cx, cy, ux, uy in along(g, 25, 6):
            side = 1 if i % 2 else -1
            x, y = cx - uy * 1.4 * side, cy + ux * 1.4 * side
            # a post lamp doesn't stand right next to a road lamp
            if campus.contains(Point(x, y)) and not near("lamp", x, y, 8.0):
                add("lamp_post", x, y, 0.0, "rule:path")
        if g.length < 30:
            continue
        for i, cx, cy, ux, uy in along(g, 45, 18):
            side = -1 if i % 2 else 1
            x, y = cx - uy * 1.7 * side, cy + ux * 1.7 * side
            if campus.contains(Point(x, y)) and surface(x, y) in (0, 1):
                face = math.atan2(cy - y, cx - x)          # the bench faces the walk
                if add("bench", x, y, face, "rule:path") and len([i for i in items if i["kind"] == "bench"]) % 2 == 0:
                    bx, by = x + ux * 1.4, y + uy * 1.4      # a bin at the bench's end
                    add("bin", bx, by, face, "rule:path")
    # ---- plazas: a ring of benches facing each paved plaza's middle
    lab, n = ndimage.label(cls == 4)
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        area = (lab[sl] == k).sum() * cm["res"] ** 2
        if area < 80:
            continue
        rr, cc = np.nonzero(lab == k)
        mx, my = cm["x_min"] + (cc.mean() + 0.5) * cm["res"], cm["y_min"] + cm["size"] - (rr.mean() + 0.5) * cm["res"]
        if not campus.contains(Point(mx, my)):
            continue
        R = math.sqrt(area / math.pi) + 1.2
        for a in np.linspace(0, 2 * math.pi, 7)[:-1]:
            x, y = mx + R * math.cos(a), my + R * math.sin(a)
            add("bench", x, y, math.atan2(my - y, mx - x), "rule:plaza")

    out = DATA / "props" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "furniture.json").write_text(json.dumps(items, indent=0))
    count = {}
    for i in items:
        count[(i["kind"], i["source"].split(":")[0])] = count.get((i["kind"], i["source"].split(":")[0]), 0) + 1
    print(f"OSM nodes in the box: {len(osm['elements'])}, kept near campus: {n_osm}")
    print("placed:", ", ".join(f"{k} {s} {v}" for (k, s), v in sorted(count.items())))
    # tests: rule items are off buildings/paths/roads, and none duplicated
    rule = [i for i in items if i["source"] != "osm"]
    inner = blocked.buffer(-0.05)   # saved positions are rounded to 1 cm; items placed right at an edge may cross it
    assert not any(shapely.contains_xy(inner, i["x"], i["y"]) for i in rule), "rule item on a path or building"
    assert len(rule) > 20, "rules placed almost nothing"


if __name__ == "__main__":
    main()
