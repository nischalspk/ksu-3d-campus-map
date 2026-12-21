"""Vector illustration map of Kentucky State University (pure SVG paths and text, no raster images).

Drawn from the same data as the 3D map: OpenStreetMap roads/paths/water, Overture/Microsoft/OSM building
footprints with lidar heights, the lidar tree positions, the hand-traced sports fields (official_features.py)
and the label positions of the info cards. The look (oblique buildings, soft shadows, round trees, grey roads
on a cream ground) follows the official KSU campus map, but every shape is drawn here; nothing is copied
from the university's artwork, photos, logo or seal.

    python scripts/make_vector_map.py          ->  output/KSU_Campus_Vector_Map.svg
"""
import json
import math
import random
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed" / "full"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

X0, X1, Y0, Y1 = -400.0, 850.0, -1115.0, 525.0          # metres, local frame (x east, y north)
S = 1.4                                                  # pixels per metre
HEAD = 0
W, H = (X1 - X0) * S, (Y1 - Y0) * S
FRAME = box(X0, Y0, X1, Y1)

ROAD_W = {"motorway": 14, "trunk": 13, "primary": 12, "secondary": 10, "tertiary": 8, "unclassified": 6,
          "residential": 7, "living_street": 5, "service": 4, "road": 6, "motorway_link": 6,
          "trunk_link": 6, "primary_link": 6, "secondary_link": 5, "tertiary_link": 5}
PATHS = {"footway", "path", "pedestrian", "steps", "cycleway", "track"}
LAWN, LAWN2, GROUND = "#c4dca0", "#b2d28c", "#efebe1"
ASPHALT, CASING, WALK, WATER = "#767a82", "#f6f3ec", "#f1ead6", "#9cc7e8"
BRICK, BRICK_DARK = "#b4604d", "#92493a"
ROOFS = ["#dcd9e0", "#d0cdd8", "#e6e3ea", "#cbc5cb", "#d8d2d4"]
TREES = ["#4c8a3b", "#5a9a45", "#3f7a36", "#68a84c", "#4f9040"]
AREA_FILL = {"pool": WATER, "court": "#757980", "plaza": "#e3dccb", "dirt": "#dcbf92", "turf": "#86bb6c",
             "turfDark2": "#6aa356", "turfDark": "#2f6a3a", "gold": "#e9c23c", "track": "#8b8b92",
             "infield": "#7fb668", "mound": "#d9c29c", "line": "#ffffff"}
LAYER = {"turfDark2": 1, "plaza": 1, "turf": 2, "infield": 4, "turfDark": 3, "dirt": 3, "court": 3, "track": 3,
         "pool": 3, "mound": 5, "gold": 4, "line": 5}


def P(x, y):
    return round((x - X0) * S, 1), round((Y1 - y) * S + HEAD, 1)


def pts(coords):
    return " ".join("%s,%s" % P(x, y) for x, y in coords)


def path_d(coords, close=True):
    c = list(coords)
    d = "M" + "L".join("%s,%s" % P(x, y) for x, y in c)
    return d + ("Z" if close else "")


def poly_d(poly):
    d = path_d(poly.exterior.coords[:-1])
    for r in poly.interiors:
        d += path_d(r.coords[:-1])
    return d


def geoms(g):
    return list(g.geoms) if hasattr(g, "geoms") else [g]


def load(name):
    return json.load(open(PROC / f"{name}.geojson", encoding="utf-8"))["features"]


def main():
    rnd = random.Random(7)
    out = []
    add = out.append

    # ---------------------------------------------------------------- ground
    add(f'<rect x="0" y="0" width="{W:.0f}" height="{H:.0f}" fill="{GROUND}"/>')
    add('<g id="ground">')
    for f in load("green"):
        g = shape(f["geometry"]).intersection(FRAME)
        for p in geoms(g):
            if isinstance(p, Polygon) and not p.is_empty:
                add(f'<path d="{poly_d(p)}" fill="{LAWN}" fill-rule="evenodd"/>')
    ring = json.load(open(ROOT / "data" / "official" / "boundary.json"))["rings"]
    campus = [Polygon(r).buffer(0).intersection(FRAME) for r in ring]
    for p in campus:
        for q in geoms(p):
            if isinstance(q, Polygon) and not q.is_empty:
                add(f'<path d="{poly_d(q)}" fill="{LAWN2}" fill-rule="evenodd"/>')
    for f in load("water"):
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, Polygon) and not p.is_empty:
                add(f'<path d="{poly_d(p)}" fill="{WATER}" stroke="#7fb0d6" stroke-width="1"/>')
    for f in load("waterways"):
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, LineString) and not p.is_empty:
                add(f'<path d="{path_d(p.coords, False)}" fill="none" stroke="{WATER}" stroke-width="{4 * S:.1f}" stroke-linecap="round"/>')
    add("</g>")

    # ---------------------------------------------------------------- parking, roads, paths
    add('<g id="parking">')
    for f in load("parking"):
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, Polygon) and not p.is_empty:
                add(f'<path d="{poly_d(p)}" fill="{ASPHALT}"/>')
    add("</g>")

    roads = []
    for f in load("roads"):
        hw = f["properties"].get("highway")
        if hw not in ROAD_W:
            continue
        g = shape(f["geometry"]).intersection(FRAME)
        for p in geoms(g):
            if isinstance(p, LineString) and not p.is_empty:
                roads.append((ROAD_W[hw], p))
    roads.sort(key=lambda r: r[0])
    add('<g id="roads-casing" fill="none" stroke-linecap="round" stroke-linejoin="round">')
    for w, p in roads:
        add(f'<path d="{path_d(p.coords, False)}" stroke="{CASING}" stroke-width="{(w + 1.6) * S:.1f}"/>')
    add("</g>")
    add('<g id="roads" fill="none" stroke-linecap="round" stroke-linejoin="round">')
    for w, p in roads:
        add(f'<path d="{path_d(p.coords, False)}" stroke="{ASPHALT}" stroke-width="{w * S:.1f}"/>')
    add("</g>")
    add(f'<g id="paths" fill="none" stroke="{WALK}" stroke-linecap="round" stroke-linejoin="round">')
    for f in load("paths"):
        if f["properties"].get("highway") not in PATHS:
            continue
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, LineString) and not p.is_empty:
                add(f'<path d="{path_d(p.coords, False)}" stroke-width="{2.2 * S:.1f}"/>')
    add("</g>")

    # ---------------------------------------------------------------- the hand-traced sports and yard features
    feat = json.load(open(ROOT / "data" / "official" / "features.json", encoding="utf-8"))
    add('<g id="fields">')
    for a in sorted(feat["areas"], key=lambda a: LAYER.get(a["k"], 3)):
        col = AREA_FILL.get(a["k"])
        if col:
            d = "".join(path_d(r) for r in a["r"])
            add(f'<path d="{d}" fill="{col}" fill-rule="evenodd"/>')
    for l in feat["lines"]:
        col = AREA_FILL.get(l["k"], "#ffffff")
        add(f'<path d="{path_d(l["p"], False)}" fill="none" stroke="{col}" stroke-width="{max(l.get("w", 0.3) * S, 0.5):.2f}" stroke-linejoin="round"/>')
    for t in feat["texts"]:
        (ax, ay), (bx, by) = t["a"], t["b"]
        x, y = P(ax, ay)
        ang = -math.degrees(math.atan2(by - ay, bx - ax))
        size = t["h"] * S * 0.95
        length = math.hypot(bx - ax, by - ay) * S
        add(f'<text x="{x}" y="{y}" transform="rotate({ang:.1f} {x} {y})" font-family="Arial Black, Arial, sans-serif" '
            f'font-weight="900" font-size="{size:.1f}" fill="{t.get("c", "#ffffff")}" textLength="{length:.0f}" '
            f'lengthAdjust="spacingAndGlyphs">{t["t"]}</text>')
    add("</g>")

    # ---------------------------------------------------------------- buildings and trees, drawn north to south
    blds = []
    for f in load("buildings"):
        g = shape(f["geometry"])
        if not g.intersects(FRAME):
            continue
        p = f["properties"]
        blds.append((g, p))
    foot = prep(Polygon().union(box(0, 0, 0, 0)))  # placeholder, replaced below
    union = None
    from shapely.ops import unary_union
    union = prep(unary_union([g.buffer(1.0) for g, _ in blds]))

    items = []
    shadows = []
    for g, p in blds:
        h = float(p.get("height") or 5.0)
        h = max(3.0, min(h, 30.0))
        up = h * 0.62
        campus_b = bool(p.get("on_campus"))
        roof = ROOFS[hash(p["osm_id"]) % len(ROOFS)]
        wall = BRICK if campus_b else "#cdb7a6"
        wall_dark = BRICK_DARK if campus_b else "#b5a08f"
        name = (p.get("name") or "").lower()
        if "barn" in name:
            wall, wall_dark, roof = "#b9362c", "#8e2a22", "#cfcdd2"
        for poly in geoms(g):
            if not isinstance(poly, Polygon):
                continue
            c = list(poly.exterior.coords)
            shadows.append("M" + "L".join("%s,%s" % P(x + h * 0.55, y - h * 0.4) for x, y in c) + "Z")
            parts = []
            for (xa, ya), (xb, yb) in zip(c[:-1], c[1:]):
                if math.hypot(xb - xa, yb - ya) < 0.2:
                    continue
                nx, ny = (yb - ya), -(xb - xa)
                if poly.exterior.is_ccw is False:
                    nx, ny = -nx, -ny
                if ny < -0.02:                      # the wall faces south: visible
                    shade = wall if nx > -0.3 * abs(ny) - 0.0001 else wall_dark
                    ax, ay = P(xa, ya)
                    bx, by = P(xb, yb)
                    parts.append(f'<path d="M{ax},{ay}L{bx},{by}L{bx},{by - up * S:.1f}L{ax},{ay - up * S:.1f}Z" fill="{shade}" stroke="{shade}" stroke-width="0.4"/>')
            rc = [P(x, y) for x, y in c]
            rd = "M" + "L".join(f"{x},{y - up * S:.1f}" for x, y in rc) + "Z"
            for r in poly.interiors:
                rd += "M" + "L".join(f"{x},{y - up * S:.1f}" for x, y in [P(a, b) for a, b in r.coords]) + "Z"
            parts.append(f'<path d="{rd}" fill="{roof}" fill-rule="evenodd" stroke="#ffffff" stroke-opacity=".75" stroke-width=".7" stroke-linejoin="round"/>')
            items.append((poly.centroid.y - 0.001 * h, "".join(parts)))

    t = np.load(ROOT / "data" / "props" / "full" / "trees.npy")
    keep = (t[:, 0] > X0 - 5) & (t[:, 0] < X1 + 5) & (t[:, 1] > Y0 - 5) & (t[:, 1] < Y1 + 5)
    ntree = 0
    for x, y, z, sc, rot in t[keep]:
        if union.contains(Point(float(x), float(y))):
            continue
        r = (2.6 + float(sc) * 1.5) * S * 0.5 * 1.8
        cx, cy = P(float(x), float(y))
        col = TREES[int(abs(x * 7 + y * 13)) % len(TREES)]
        items.append((float(y) + 4.0, f'<ellipse cx="{cx + r * .35:.1f}" cy="{cy + r * .45:.1f}" rx="{r:.1f}" ry="{r * .8:.1f}" fill="#2c4a2a" fill-opacity=".28"/>'
                      f'<circle cx="{cx}" cy="{cy - r * .55:.1f}" r="{r:.1f}" fill="{col}"/>'
                      f'<circle cx="{cx - r * .3:.1f}" cy="{cy - r * .85:.1f}" r="{r * .5:.1f}" fill="#ffffff" fill-opacity=".14"/>'))
        ntree += 1

    add(f'<path id="shadows" d="{"".join(shadows)}" fill="#1f2a3a" fill-opacity=".2"/>')
    add('<g id="buildings-and-trees">')
    for _, svg in sorted(items, key=lambda i: -i[0]):
        add(svg)
    add("</g>")

    # ---------------------------------------------------------------- labels
    labels = []
    mani = json.load(open(ROOT / "web" / "data" / "manifest.json", encoding="utf-8"))
    for pl in mani.get("places", []):
        labels.append((pl["name"], pl["anchor"][0], pl["anchor"][1], 0))
    info = json.load(open(ROOT / "web" / "data" / "info.json", encoding="utf-8"))["cards"]
    for c in info:
        if c.get("pos"):
            labels.append((c["name"], c["pos"][0], c["pos"][1], 1))
    names = {"Alumni Stadium": "Alumni Stadium Complex"}
    placed = []
    add('<g id="labels" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-weight="700" font-size="10.5" text-anchor="middle">')
    seen = set()
    for name, x, y, pri in sorted(labels, key=lambda l: l[3]):
        name = names.get(name, name)
        short = name.replace("Community Education Center", "Education Ctr").replace(" and Alumni House", "")
        if short in seen or not (X0 < x < X1 and Y0 < y < Y1):
            continue
        cx, cy = P(x, y)
        cy -= 18
        wlab = len(short) * 5.9 + 6
        r = (cx - wlab / 2, cy - 12, cx + wlab / 2, cy + 4)
        if any(not (r[2] < q[0] or r[0] > q[2] or r[3] < q[1] or r[1] > q[3]) for q in placed):
            continue
        placed.append(r)
        seen.add(short)
        add(f'<text x="{cx}" y="{cy:.1f}" fill="#12482c" stroke="#ffffff" stroke-width="3.2" stroke-linejoin="round" paint-order="stroke">{short.replace("&", "&amp;")}</text>')
    add("</g>")

    # ---------------------------------------------------------------- frame, title, compass, scale, legend
    add(f'<g id="furniture" font-family="Segoe UI, Helvetica, Arial, sans-serif">')
    add(f'<rect x="1.5" y="1.5" width="{W - 3:.0f}" height="{H - 3:.0f}" fill="none" stroke="#1d5a3a" stroke-width="3"/>')
    add('<g transform="translate(26,26)"><rect width="420" height="86" rx="10" fill="#ffffff" fill-opacity=".92" stroke="#1d5a3a" stroke-width="2"/>'
        '<text x="18" y="38" font-size="27" font-weight="800" fill="#1d5a3a">Kentucky State University</text>'
        '<text x="18" y="62" font-size="14" fill="#385a48">Campus illustration map · Frankfort, Kentucky</text></g>')
    cx, cy = W - 70, 70
    add(f'<g transform="translate({cx},{cy})"><circle r="30" fill="#ffffff" fill-opacity=".92" stroke="#1d5a3a" stroke-width="2"/>'
        '<path d="M0,-24L8,8L0,2L-8,8Z" fill="#1d5a3a"/><text y="22" font-size="13" font-weight="800" text-anchor="middle" fill="#1d5a3a">N</text></g>')
    sx, sy = 30, H - 44
    add(f'<g transform="translate({sx},{sy})"><rect x="-10" y="-20" width="{200 * S / 1.4 * 1 + 40:.0f}" height="48" rx="8" fill="#ffffff" fill-opacity=".9"/>'
        f'<path d="M0,0H{200 * S:.0f}" stroke="#1d5a3a" stroke-width="3"/>'
        f'<path d="M0,-6V6M{100 * S:.0f},-6V6M{200 * S:.0f},-6V6" stroke="#1d5a3a" stroke-width="2"/>'
        f'<text x="0" y="22" font-size="12" fill="#1d5a3a">0</text><text x="{100 * S:.0f}" y="22" font-size="12" text-anchor="middle" fill="#1d5a3a">100 m</text>'
        f'<text x="{200 * S:.0f}" y="22" font-size="12" text-anchor="end" fill="#1d5a3a">200 m</text></g>')
    lx, ly = W - 250, H - 190
    items_l = [(BRICK, "Campus building"), ("#cdb7a6", "Other building"), (ASPHALT, "Road / parking"), (AREA_FILL["turf"], "Sports field"),
               (WATER, "Water"), (TREES[0], "Trees")]
    add(f'<g transform="translate({lx},{ly})"><rect width="220" height="{26 + 24 * len(items_l)}" rx="10" fill="#ffffff" fill-opacity=".92" stroke="#1d5a3a" stroke-width="1.5"/>')
    for i, (col, txt) in enumerate(items_l):
        add(f'<rect x="14" y="{18 + 24 * i}" width="22" height="14" rx="3" fill="{col}"/><text x="46" y="{30 + 24 * i}" font-size="13" fill="#24402f">{txt}</text>')
    add("</g>")
    add(f'<text x="{W - 24:.0f}" y="{H - 14:.0f}" font-size="10" text-anchor="end" fill="#385a48">Map data © OpenStreetMap contributors · Buildings: Overture Maps / Microsoft · Lidar &amp; terrain: USGS 3DEP, KyFromAbove · Reference: official KSU campus map</text>')
    add("</g>")

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}">'
           f'<title>Kentucky State University campus illustration map</title>'
           f'<desc>Vector illustration; shapes and text only, no embedded raster images.</desc>' + "\n".join(out) + "</svg>")
    dest = OUT / "KSU_Campus_Vector_Map.svg"
    dest.write_text(svg, encoding="utf-8")
    print(f"{len(blds)} buildings, {ntree} trees, {len(placed)} labels -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    assert "<image" not in svg


if __name__ == "__main__":
    main()
