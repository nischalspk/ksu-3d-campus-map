"""The 3D map of Kentucky State University as a vector drawing (SVG).

A fixed oblique camera (looking north-north-west, 52 degrees down) projects the real data into plain SVG shapes:
the lidar terrain as shaded 3D facets, roads, paths, lawns, water and sports fields draped on it, every building
extruded from its footprint to its lidar height with lit and shaded walls, and every tree as a shadowed crown.
Shapes are drawn far to near (painter's algorithm), so it reads as a 3D scene but stays fully scalable
vector artwork: no raster images anywhere.

    python scripts/make_vector_3d.py     ->  output/KSU_Campus_3D_Vector_Map.svg

The hand-modelled roofs, porches and stands of the interactive map are simplified here to extruded footprints.
Nothing is taken from the university's artwork, photos, logo or seal.
"""
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.ops import unary_union
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed" / "full"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

X0, X1, Y0, Y1 = -400.0, 850.0, -1115.0, 525.0
FRAME = box(X0, Y0, X1, Y1)
Z0 = 235.0                                  # heights are metres above the anchor
S = 1.25                                    # pixels per metre
AZ = math.radians(-22.0)                    # camera heading (0 = looking north, negative = toward north-west)
PITCH = math.radians(52.0)
FWD = (math.sin(AZ), math.cos(AZ))
RGT = (math.cos(AZ), -math.sin(AZ))
LIGHT_H = (-0.62, 0.48)                     # the sun's horizontal direction (from the west-north-west)
LIGHT = np.array([-0.45, 0.35, 0.82]); LIGHT /= np.linalg.norm(LIGHT)

ROAD_W = {"motorway": 14, "trunk": 13, "primary": 12, "secondary": 10, "tertiary": 8, "unclassified": 6,
          "residential": 7, "living_street": 5, "service": 4, "road": 6, "motorway_link": 6,
          "trunk_link": 6, "primary_link": 6, "secondary_link": 5, "tertiary_link": 5}
PATHS = {"footway", "path", "pedestrian", "steps", "cycleway", "track"}
LAWN, LAWN2, GROUND = "#bfd99b", "#aed089", "#ece7da"
ASPHALT, CASING, WALK, WATER = "#767a82", "#f4f1e9", "#f1ead6", "#9cc7e8"
BRICK = "#b4604d"
ROOFS = ["#dcd9e0", "#d0cdd8", "#e6e3ea", "#cbc5cb", "#d8d2d4"]
TREES = ["#4c8a3b", "#5a9a45", "#3f7a36", "#68a84c", "#4f9040"]
AREA_FILL = {"pool": WATER, "court": "#757980", "plaza": "#e3dccb", "dirt": "#dcbf92", "turf": "#86bb6c",
             "turfDark2": "#6aa356", "turfDark": "#2f6a3a", "gold": "#e9c23c", "track": "#8b8b92",
             "infield": "#7fb668", "mound": "#d9c29c", "line": "#ffffff"}
LAYER = {"turfDark2": 1, "plaza": 1, "turf": 2, "infield": 4, "turfDark": 3, "dirt": 3, "court": 3, "track": 3,
         "pool": 3, "mound": 5, "gold": 4, "line": 5}

dem = json.load(open(ROOT / "data" / "dem" / "dem_full.json"))
DZ = np.load(ROOT / "data" / "dem" / "dem_full.npy").astype(float)


def ground(x, y):
    c = np.clip(np.round((np.asarray(x) - dem["x_min"]) / dem["cell"]).astype(int), 0, DZ.shape[1] - 1)
    r = np.clip(np.round((dem["y_max"] - np.asarray(y)) / dem["cell"]).astype(int), 0, DZ.shape[0] - 1)
    return DZ[r, c] - Z0


def view(x, y, z):
    """Oblique projection: returns (screen x, screen up, depth). Depth grows away from the camera."""
    u = x * RGT[0] + y * RGT[1]
    v = x * FWD[0] + y * FWD[1]
    return u * S, (v * math.sin(PITCH) + z * math.cos(PITCH)) * S, v


# the projected extent decides the page size
cs = [view(x, y, z) for x in (X0, X1) for y in (Y0, Y1) for z in (-80.0, 30.0)]
UMIN, UMAX = min(c[0] for c in cs), max(c[0] for c in cs)
VMIN, VMAX = min(c[1] for c in cs), max(c[1] for c in cs)
MARGIN = 40
W, H = UMAX - UMIN + 2 * MARGIN, VMAX - VMIN + 2 * MARGIN


def P(x, y, z=None):
    if z is None:
        z = float(ground(x, y))
    sx, up, _ = view(x, y, z)
    return round(sx - UMIN + MARGIN, 1), round(VMAX - up + MARGIN, 1)


def drape(coords, step=14.0, closed=False):
    g = LineString(coords).segmentize(step) if len(coords) > 1 else LineString(coords)
    c = np.array(g.coords)
    z = ground(c[:, 0], c[:, 1]) + 0.15
    return [P(float(x), float(y), float(zz)) for (x, y), zz in zip(c, z)]


def d_of(pp, close):
    return "M" + "L".join("%s,%s" % p for p in pp) + ("Z" if close else "")


def poly_d(poly, step=14.0):
    d = d_of(drape(list(poly.exterior.coords), step), True)
    for r in poly.interiors:
        d += d_of(drape(list(r.coords), step), True)
    return d


def geoms(g):
    return list(g.geoms) if hasattr(g, "geoms") else [g]


def load(name):
    return json.load(open(PROC / f"{name}.geojson", encoding="utf-8"))["features"]


def tint(hexcol, f):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    f = max(0.0, f)
    return "#%02x%02x%02x" % tuple(min(255, int(c * f)) for c in (r, g, b))


def main():
    out = []
    add = out.append
    corners = [P(x, y, float(ground(x, y))) for x, y in ((X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1))]
    add(f'<defs><clipPath id="frame"><path d="{d_of(corners, True)}"/></clipPath></defs>')
    add(f'<rect width="{W:.0f}" height="{H:.0f}" fill="#f7f4ec"/>')
    add('<g clip-path="url(#frame)">')
    add(f'<path d="{d_of(corners, True)}" fill="{GROUND}"/>')

    # ------------------------------------------------------------ draped ground
    add('<g id="lawns">')
    for f in load("green"):
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, Polygon) and not p.is_empty:
                add(f'<path d="{poly_d(p)}" fill="{LAWN}" fill-rule="evenodd"/>')
    ring = json.load(open(ROOT / "data" / "official" / "boundary.json"))["rings"]
    for r in ring:
        for q in geoms(Polygon(r).buffer(0).intersection(FRAME)):
            if isinstance(q, Polygon) and not q.is_empty:
                add(f'<path d="{poly_d(q, 20)}" fill="{LAWN2}" fill-rule="evenodd"/>')
    for f in load("water"):
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, Polygon) and not p.is_empty:
                add(f'<path d="{poly_d(p, 20)}" fill="{WATER}" stroke="#7fb0d6" stroke-width="1"/>')
    for f in load("waterways"):
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, LineString) and not p.is_empty:
                add(f'<path d="{d_of(drape(list(p.coords)), False)}" fill="none" stroke="{WATER}" stroke-width="{4 * S:.1f}" stroke-linecap="round"/>')
    add("</g>")
    add('<g id="parking">')
    for f in load("parking"):
        for p in geoms(shape(f["geometry"]).intersection(FRAME)):
            if isinstance(p, Polygon) and not p.is_empty:
                add(f'<path d="{poly_d(p, 10)}" fill="{ASPHALT}"/>')
    add("</g>")
    roads = []
    for f in load("roads"):
        hw = f["properties"].get("highway")
        if hw in ROAD_W:
            for p in geoms(shape(f["geometry"]).intersection(FRAME)):
                if isinstance(p, LineString) and not p.is_empty:
                    roads.append((ROAD_W[hw], p))
    roads.sort(key=lambda r: r[0])
    add('<g id="roads-casing" fill="none" stroke-linecap="round" stroke-linejoin="round">')
    for w, p in roads:
        add(f'<path d="{d_of(drape(list(p.coords), 10), False)}" stroke="{CASING}" stroke-width="{(w + 1.6) * S:.1f}"/>')
    add("</g>")
    add('<g id="roads" fill="none" stroke-linecap="round" stroke-linejoin="round">')
    for w, p in roads:
        add(f'<path d="{d_of(drape(list(p.coords), 10), False)}" stroke="{ASPHALT}" stroke-width="{w * S:.1f}"/>')
    add("</g>")
    add(f'<g id="paths" fill="none" stroke="{WALK}" stroke-linecap="round" stroke-linejoin="round">')
    for f in load("paths"):
        if f["properties"].get("highway") in PATHS:
            for p in geoms(shape(f["geometry"]).intersection(FRAME)):
                if isinstance(p, LineString) and not p.is_empty:
                    add(f'<path d="{d_of(drape(list(p.coords), 10), False)}" stroke-width="{2.2 * S:.1f}"/>')
    add("</g>")

    feat = json.load(open(ROOT / "data" / "official" / "features.json", encoding="utf-8"))
    add('<g id="fields">')
    for a in sorted(feat["areas"], key=lambda a: LAYER.get(a["k"], 3)):
        col = AREA_FILL.get(a["k"])
        if col:
            lay = LAYER.get(a["k"], 3)
            add(f'<path d="{"".join(d_of(drape(r + [r[0]], 6), True) for r in a["r"])}" fill="{col}" fill-rule="evenodd"/>')
    for l in feat["lines"]:
        add(f'<path d="{d_of(drape(l["p"], 6), False)}" fill="none" stroke="{AREA_FILL.get(l["k"], "#fff")}" '
            f'stroke-width="{max(l.get("w", 0.3) * S, 0.5):.2f}" stroke-linejoin="round"/>')
    add("</g>")

    # ------------------------------------------------------------ terrain relief: lit and shaded facets
    step = 10.0
    xs = np.arange(X0, X1 + step, step)
    ys = np.arange(Y0, Y1 + step, step)
    gx, gy = np.meshgrid(xs, ys)
    gz = ground(gx, gy)
    dzdx = np.gradient(gz, step, axis=1)
    dzdy = np.gradient(gz, step, axis=0)
    nrm = np.stack([-dzdx, -dzdy, np.ones_like(gz)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    lam = nrm @ LIGHT
    flat = float(LIGHT[2])
    dark, light = {}, {}
    for i in range(len(ys) - 1):
        for j in range(len(xs) - 1):
            l = float(lam[i, j])
            q = [P(float(xs[j]), float(ys[i]), float(gz[i, j])), P(float(xs[j + 1]), float(ys[i]), float(gz[i, j + 1])),
                 P(float(xs[j + 1]), float(ys[i + 1]), float(gz[i + 1, j + 1])), P(float(xs[j]), float(ys[i + 1]), float(gz[i + 1, j]))]
            if l < flat - 0.06:
                dark.setdefault(min(6, int((flat - l - 0.03) / 0.06)), []).append(d_of(q, True))
            elif l > flat + 0.07:
                light.setdefault(min(4, int((l - flat - 0.04) / 0.06)), []).append(d_of(q, True))
    add('<g id="relief" stroke-width="0.6" stroke-linejoin="round">')
    for k, ds in sorted(dark.items()):
        op = min(0.34, 0.06 + 0.05 * k)
        add(f'<path d="{"".join(ds)}" fill="#1f3a2a" fill-opacity="{op:.2f}" stroke="#1f3a2a" stroke-opacity="{op:.2f}"/>')
    for k, ds in sorted(light.items()):
        op = min(0.22, 0.05 + 0.04 * k)
        add(f'<path d="{"".join(ds)}" fill="#ffffff" fill-opacity="{op:.2f}" stroke="#ffffff" stroke-opacity="{op:.2f}"/>')
    add("</g>")

    # ------------------------------------------------------------ buildings and trees, far to near
    blds = []
    for f in load("buildings"):
        g = shape(f["geometry"])
        if g.intersects(FRAME):
            blds.append((g, f["properties"]))
    union = prep(unary_union([g.buffer(1.0) for g, _ in blds]))

    items, shadows, tops = [], [], []
    for g, p in blds:
        h = max(3.0, min(float(p.get("height") or 5.0), 32.0))
        campus_b = bool(p.get("on_campus"))
        roof = ROOFS[hash(p["osm_id"]) % len(ROOFS)]
        wall = BRICK if campus_b else "#cdb7a6"
        name = (p.get("name") or "").lower()
        if "barn" in name:
            wall, roof = "#b9362c", "#cfcdd2"
        for poly in geoms(g):
            if not isinstance(poly, Polygon):
                continue
            ring = list(poly.exterior.coords)
            zs = ground(np.array([c[0] for c in ring]), np.array([c[1] for c in ring]))
            zb = float(zs.min())
            ccw = poly.exterior.is_ccw
            parts = []
            order = []
            for k in range(len(ring) - 1):
                (xa, ya), (xb, yb) = ring[k], ring[k + 1]
                dx, dy = xb - xa, yb - ya
                L = math.hypot(dx, dy)
                if L < 0.2:
                    continue
                nx, ny = (dy / L, -dx / L) if ccw else (-dy / L, dx / L)     # outward normal
                if nx * FWD[0] + ny * FWD[1] < -0.02:                          # faces the camera
                    f_ = 0.80 + 0.36 * (nx * LIGHT_H[0] + ny * LIGHT_H[1])
                    col = tint(wall, f_)
                    a0, b0 = P(xa, ya, float(zs[k])), P(xb, yb, float(zs[k + 1]))
                    a1, b1 = P(xa, ya, zb + h), P(xb, yb, zb + h)
                    order.append(f'<path d="M{a0[0]},{a0[1]}L{b0[0]},{b0[1]}L{b1[0]},{b1[1]}L{a1[0]},{a1[1]}Z" fill="{col}" stroke="{col}" stroke-width="0.5" stroke-linejoin="round"/>')
            top = d_of([P(x, y, zb + h) for x, y in ring], True)
            for r in poly.interiors:
                top += d_of([P(x, y, zb + h) for x, y in r.coords], True)
            order.append(f'<path d="{top}" fill="{roof}" fill-rule="evenodd" stroke="#ffffff" stroke-opacity=".7" stroke-width=".6" stroke-linejoin="round"/>')
            # the building's shadow on the ground, thrown away from the sun
            sh = [P(x + h * 0.55, y - h * 0.42, float(ground(x, y)) + 0.1) for x, y in ring]
            shadows.append((view(poly.centroid.x, poly.centroid.y, 0)[2], d_of(sh, True)))
            items.append((view(poly.centroid.x, poly.centroid.y, 0)[2], "".join(order)))
            tops.append((poly.centroid.x, poly.centroid.y, zb + h, p.get("name") or ""))

    t = np.load(ROOT / "data" / "props" / "full" / "trees.npy")
    keep = (t[:, 0] > X0 - 5) & (t[:, 0] < X1 + 5) & (t[:, 1] > Y0 - 5) & (t[:, 1] < Y1 + 5)
    ntree = 0
    for x, y, z, sc, rot in t[keep]:
        if union.contains(Point(float(x), float(y))):
            continue
        rad = (2.6 + float(sc) * 1.5) * 0.9
        zg = float(ground(x, y))
        top = zg + rad * 3.0
        cx, cy = P(float(x), float(y), top)
        gx_, gy_ = P(float(x) + rad * 1.2, float(y) - rad * 0.9, zg)
        rp = rad * S
        col = TREES[int(abs(x * 7 + y * 13)) % len(TREES)]
        bx, by = P(float(x), float(y), zg)
        items.append((view(float(x), float(y), 0)[2] - 0.5,
                      f'<ellipse cx="{gx_}" cy="{gy_}" rx="{rp * 1.2:.1f}" ry="{rp * .7:.1f}" fill="#24402a" fill-opacity=".30"/>'
                      f'<path d="M{bx},{by}L{cx},{cy + rp * .6:.1f}" stroke="#5b4630" stroke-width="{max(rp * .18, .6):.1f}"/>'
                      f'<circle cx="{cx}" cy="{cy}" r="{rp:.1f}" fill="{col}"/>'
                      f'<circle cx="{cx - rp * .3:.1f}" cy="{cy - rp * .35:.1f}" r="{rp * .5:.1f}" fill="#ffffff" fill-opacity=".16"/>'))
        ntree += 1

    add(f'<g id="shadows" fill="#1f2a3a" fill-opacity=".2">' + "".join(f'<path d="{d}"/>' for _, d in sorted(shadows, key=lambda s: -s[0])) + "</g>")
    add('<g id="buildings-and-trees">')
    for _, svg in sorted(items, key=lambda i: -i[0]):
        add(svg)
    add("</g></g>")

    # ------------------------------------------------------------ labels
    labels = []
    mani = json.load(open(ROOT / "web" / "data" / "manifest.json", encoding="utf-8"))
    for pl in mani.get("places", []):
        labels.append((pl["name"], pl["anchor"][0], pl["anchor"][1], 0))
    for c in json.load(open(ROOT / "web" / "data" / "info.json", encoding="utf-8"))["cards"]:
        if c.get("pos"):
            labels.append((c["name"], c["pos"][0], c["pos"][1], 1))
    names = {"Alumni Stadium": "Alumni Stadium Complex"}
    bl = [(Point(x, y), z) for x, y, z, _ in tops]
    placed = []
    add('<g id="labels" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-weight="700" font-size="10.5" text-anchor="middle">')
    seen = set()
    for name, x, y, pri in sorted(labels, key=lambda l: l[3]):
        name = names.get(name, name)
        short = name.replace("Community Education Center", "Education Ctr").replace(" and Alumni House", "")
        if short in seen or not (X0 < x < X1 and Y0 < y < Y1):
            continue
        zg = float(ground(x, y))
        near = [z for (pt, z) in bl if abs(pt.x - x) < 25 and abs(pt.y - y) < 25]
        zt = max(near) if near else zg + 4
        cx, cy = P(x, y, max(zt, zg) + 7)
        wlab = len(short) * 5.9 + 6
        r = (cx - wlab / 2, cy - 12, cx + wlab / 2, cy + 4)
        if any(not (r[2] < q[0] or r[0] > q[2] or r[3] < q[1] or r[1] > q[3]) for q in placed):
            continue
        placed.append(r)
        seen.add(short)
        add(f'<text x="{cx}" y="{cy:.1f}" fill="#12482c" stroke="#ffffff" stroke-width="3.2" stroke-linejoin="round" paint-order="stroke">{short.replace("&", "&amp;")}</text>')
    add("</g>")

    # ------------------------------------------------------------ title, compass, scale, legend, credit
    add('<g id="furniture" font-family="Segoe UI, Helvetica, Arial, sans-serif">')
    add(f'<rect x="1.5" y="1.5" width="{W - 3:.0f}" height="{H - 3:.0f}" fill="none" stroke="#1d5a3a" stroke-width="3"/>')
    add('<g transform="translate(26,26)"><rect width="440" height="86" rx="10" fill="#ffffff" fill-opacity=".93" stroke="#1d5a3a" stroke-width="2"/>'
        '<text x="18" y="38" font-size="27" font-weight="800" fill="#1d5a3a">Kentucky State University</text>'
        '<text x="18" y="62" font-size="14" fill="#385a48">3D campus map, vector edition · Frankfort, Kentucky</text></g>')
    nx, ny = -FWD[0] * -1, 0  # north on screen: the direction (0,1) in world -> (u, v) of the camera
    ux, vy = 0 * RGT[0] + 1 * RGT[1], 0 * FWD[0] + 1 * FWD[1]
    ang = math.atan2(ux, vy * math.sin(PITCH))
    add(f'<g transform="translate({W - 80:.0f},80)"><circle r="34" fill="#ffffff" fill-opacity=".93" stroke="#1d5a3a" stroke-width="2"/>'
        f'<g transform="rotate({math.degrees(ang):.0f})"><path d="M0,-26L9,9L0,3L-9,9Z" fill="#1d5a3a"/></g>'
        f'<text y="-38" font-size="13" font-weight="800" text-anchor="middle" fill="#1d5a3a">N</text></g>')
    add(f'<g transform="translate(30,{H - 52:.0f})"><rect x="-10" y="-20" width="{200 * S + 30:.0f}" height="50" rx="8" fill="#fff" fill-opacity=".92"/>'
        f'<path d="M0,0H{200 * S:.0f}" stroke="#1d5a3a" stroke-width="3"/><path d="M0,-6V6M{100 * S:.0f},-6V6M{200 * S:.0f},-6V6" stroke="#1d5a3a" stroke-width="2"/>'
        f'<text x="0" y="22" font-size="12" fill="#1d5a3a">0</text><text x="{200 * S:.0f}" y="22" font-size="12" text-anchor="end" fill="#1d5a3a">200 m (across)</text></g>')
    leg = [(BRICK, "Campus building"), ("#cdb7a6", "Other building"), (ASPHALT, "Road / parking"), (AREA_FILL["turf"], "Sports field"), (WATER, "Water"), (TREES[0], "Trees")]
    add(f'<g transform="translate({W - 250:.0f},{H - 200:.0f})"><rect width="220" height="{26 + 24 * len(leg)}" rx="10" fill="#fff" fill-opacity=".93" stroke="#1d5a3a" stroke-width="1.5"/>')
    for i, (col, txt) in enumerate(leg):
        add(f'<rect x="14" y="{18 + 24 * i}" width="22" height="14" rx="3" fill="{col}"/><text x="46" y="{30 + 24 * i}" font-size="13" fill="#24402f">{txt}</text>')
    add("</g>")
    add(f'<text x="{W - 24:.0f}" y="{H - 14:.0f}" font-size="10" text-anchor="end" fill="#385a48">Map data © OpenStreetMap contributors · Buildings: Overture Maps / Microsoft · Lidar &amp; terrain: USGS 3DEP, KyFromAbove</text>')
    add("</g>")

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}">'
           '<title>Kentucky State University 3D campus map, vector edition</title>'
           '<desc>Vector 3D projection; shapes and text only, no embedded raster images.</desc>' + "\n".join(out) + "</svg>")
    assert "<image" not in svg
    dest = OUT / "KSU_Campus_3D_Vector_Map.svg"
    dest.write_text(svg, encoding="utf-8")
    print(f"{len(blds)} buildings, {ntree} trees, {len(placed)} labels, {W:.0f}x{H:.0f}px -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
