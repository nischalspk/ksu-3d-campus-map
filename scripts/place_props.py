"""Stage 7 prep: rule-based trees and street lamps (instanced in Blender: one model, many places).

Trees: OSM trees, plus random trees in woods (dense), parks and grass (sparse), and street trees
along residential roads in the inner zone. Never on buildings, roads, parking or water.
Stage 8 replaces these with trees found in the aerial photo's canopy.
Lamps: along sidewalk roads in the inner zone, every 30 m, alternating sides.

Seeded, so a rebuild gives the same trees.
Output: data/props/<tag>/trees.npy and lamps.npy, rows (x, y, z - z0, scale, rotation_rad).

    python scripts/place_props.py --area bbox
"""
import argparse
import json
import math

import numpy as np
import shapely
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from build_meshes import ROAD_W, SIDEWALK_ROADS
from common import DATA, bbox_tag, load_config
from process_buildings import Ground

PROC = DATA / "processed"
DENSITY = {"natural=wood": 1 / 70, "landuse=forest": 1 / 70, "natural=scrub": 1 / 200,
           "leisure=park": 1 / 350, "leisure=nature_reserve": 1 / 90, "landuse=cemetery": 1 / 500,
           "landuse=grass": 1 / 900, "landuse=meadow": 1 / 1500, "landuse=recreation_ground": 1 / 800,
           "leisure=garden": 1 / 300}
MAX_TREES = 120_000


def load(tag, name):
    p = PROC / tag / f"{name}.geojson"
    return [(shape(f["geometry"]), f["properties"]) for f in json.loads(p.read_text(encoding="utf-8"))["features"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()
    cfg = load_config()
    tag = bbox_tag(args.area)
    ground = Ground(tag)
    man = json.loads((DATA / "mesh" / tag / "manifest.json").read_text())
    z0 = man["z0"]
    rng = np.random.default_rng(20261210)
    inner = Point(0, 0).buffer(cfg["inner_zone_radius_m"])

    roads = load(tag, "roads")
    blocked = unary_union(
        [g.buffer(2.0) for g, _ in load(tag, "buildings")]
        + [g.buffer(ROAD_W.get(p["highway"], 6) / 2 + 1.0) for g, p in roads]
        + [g for g, _ in load(tag, "parking")] + [g.buffer(2.0) for g, _ in load(tag, "water")]
        + [g.buffer(3.0) for g, p in load(tag, "waterways")] + [g.buffer(3.0) for g, _ in load(tag, "railways")]
    )
    shapely.prepare(blocked)

    xs, ys, kinds = [], [], []
    for g, _ in load(tag, "trees"):
        pts = [g] if g.geom_type == "Point" else [g.interpolate(s) for s in np.arange(0, g.length, 8)]
        for p in pts:
            xs.append(p.x); ys.append(p.y); kinds.append(0)
    for g, p in load(tag, "green"):
        dens = DENSITY.get(p["kind"])
        if not dens:
            continue
        n = rng.poisson(g.area * dens)
        if n == 0:
            continue
        minx, miny, maxx, maxy = g.bounds
        # oversample the bounding box, keep points inside the polygon
        k = int(n * (maxx - minx) * (maxy - miny) / g.area) + 10
        px, py = rng.uniform(minx, maxx, k), rng.uniform(miny, maxy, k)
        inside = shapely.contains_xy(g, px, py)
        px, py = px[inside][:n], py[inside][:n]
        xs += list(px); ys += list(py); kinds += [1] * len(px)
    for g, p in roads:
        if p["highway"] not in ("residential", "living_street", "tertiary", "unclassified") or not g.intersects(inner):
            continue
        off = ROAD_W.get(p["highway"], 6) / 2 + 3.5
        for s in np.arange(6, g.length, 13):
            if rng.random() > 0.6:
                continue
            a, b = g.interpolate(max(0, s - 1)), g.interpolate(min(g.length, s + 1))
            dx, dy = b.x - a.x, b.y - a.y
            d = math.hypot(dx, dy) or 1
            side = 1 if rng.random() < 0.5 else -1
            c = g.interpolate(s)
            xs.append(c.x - dy / d * off * side); ys.append(c.y + dx / d * off * side); kinds.append(2)

    xs, ys, kinds = np.array(xs), np.array(ys), np.array(kinds)
    ok = ~shapely.contains_xy(blocked, xs, ys)
    xs, ys, kinds = xs[ok], ys[ok], kinds[ok]
    if len(xs) > MAX_TREES:
        keep = rng.choice(len(xs), MAX_TREES, replace=False)
        xs, ys, kinds = xs[keep], ys[keep], kinds[keep]
    scale = np.where(kinds == 1, rng.uniform(0.75, 1.35, len(xs)), rng.uniform(0.6, 1.05, len(xs)))
    trees = np.column_stack([xs, ys, ground.at(xs, ys) - z0, scale, rng.uniform(0, 2 * math.pi, len(xs))])

    lamps = []
    for g, p in roads:
        if p["highway"] not in SIDEWALK_ROADS or not g.intersects(inner):
            continue
        off = ROAD_W.get(p["highway"], 6) / 2 + 0.8
        for i, s in enumerate(np.arange(10, g.length, 30)):
            a, b = g.interpolate(max(0, s - 1)), g.interpolate(min(g.length, s + 1))
            dx, dy = b.x - a.x, b.y - a.y
            d = math.hypot(dx, dy) or 1
            side = 1 if i % 2 else -1
            c = g.interpolate(s)
            x, y = c.x - dy / d * off * side, c.y + dx / d * off * side
            if inner.contains(Point(x, y)):
                # face the road: rotate so the lamp arm points back across it
                lamps.append((x, y, float(ground.at([x], [y])[0]) - z0, 1.0, math.atan2(-dx * side, dy * side)))
    lamps = np.array(lamps)

    out = DATA / "props" / tag
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "trees.npy", trees.astype(np.float32))
    np.save(out / "lamps.npy", lamps.astype(np.float32))
    print(f"trees: {len(trees):,} (osm {int((kinds==0).sum())}, green areas {int((kinds==1).sum()):,}, "
          f"street {int((kinds==2).sum()):,}); lamps: {len(lamps):,} -> {out}")
    # tests: nothing on buildings/roads/water, all on the ground grid
    if shapely.contains_xy(blocked, trees[:, 0], trees[:, 1]).any():
        raise SystemExit("FAILED: a tree stands on a building, road or water")
    if not np.isfinite(trees).all():
        raise SystemExit("FAILED: non-finite tree position")
    print("all prop checks passed")


if __name__ == "__main__":
    main()
