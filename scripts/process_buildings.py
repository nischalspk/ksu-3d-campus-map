"""Stage 4: turn footprints into buildings, and put every layer into local meters.

Height order (as in the guide, plus a campus step):
  1. OSM `height`                      -> source "osm_height"
  2. OSM `building:levels` x 3.5 m      -> source "osm_levels"
  3. config/campus_heights.json (KSU + town landmarks; wins over 1-2) -> "hand_guess" / "hand_checked"
  4. tiny footprints (< 70 m2)          -> 3.5 m, source "small"
  5. median of known heights within 600 m, if at least 30 are known -> "local_estimate"
  6. a usual height for the building type and footprint size        -> "type_estimate"
Random variation is seeded per building, so a rebuild gives the same town.

Each building sits on the lidar ground: walls start at the lowest ground under the footprint
(base_z, so nothing floats on slopes) and the roof is at mean ground + height (roof_z).
All heights are meters above sea level; Blender will subtract the anchor's ground height.

Output: data/processed/<tag>/*.geojson in local meters (x east, y north from the anchor).
Blender's Python has no shapely/pyproj, so everything it needs is projected here.

    python scripts/process_buildings.py --area bbox
"""
import argparse
import json
import math
import zlib
from collections import Counter

import numpy as np
from shapely import transform as shp_transform
from shapely.geometry import mapping, shape
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

from common import DATA, LAYERS, ROOT, bbox_tag, load_config, to_local

PROCESSED = DATA / "processed"
LEVEL_H = 3.5
SMALL_AREA = 70.0
NEAR_R, NEAR_MIN = 600.0, 30

# usual heights (m) by building type; 'yes' and unknown types fall back to footprint size
TYPE_H = {
    "house": 7.5, "detached": 7.5, "semidetached_house": 7.5, "residential": 8.0, "terrace": 9.0,
    "apartments": 11.0, "dormitory": 13.0, "static_caravan": 3.5, "garage": 3.0, "garages": 3.0,
    "shed": 3.0, "roof": 4.0, "carport": 3.0, "hut": 3.0, "commercial": 8.0, "retail": 6.0,
    "office": 12.0, "industrial": 9.0, "warehouse": 9.0, "church": 13.0, "school": 9.0,
    "university": 12.0, "college": 10.0, "government": 14.0, "civic": 12.0, "public": 10.0,
    "hospital": 15.0, "hotel": 15.0, "grandstand": 9.0, "parking": 10.0, "service": 4.0,
    "barn": 7.0, "farm_auxiliary": 6.0, "greenhouse": 4.0, "train_station": 8.0,
}


def size_height(area):
    if area < 150: return 4.5
    if area < 400: return 7.0
    if area < 1500: return 9.0
    if area < 5000: return 11.0
    return 13.0


def jitter(osm_id, spread=0.15):
    """Stable per-building factor in [1-spread, 1+spread]."""
    r = zlib.crc32(osm_id.encode()) / 0xFFFFFFFF
    return 1.0 + spread * (2 * r - 1)


def parse_m(v):
    try:
        return float(str(v).lower().replace("m", "").replace(",", ".").split(";")[0].strip())
    except ValueError:
        return None


class Ground:
    def __init__(self, tag):
        self.z = np.load(DATA / "dem" / f"dem_{tag}.npy")
        m = json.loads((DATA / "dem" / f"dem_{tag}.json").read_text())
        self.x0, self.y1, self.c = m["x_min"], m["y_max"], m["cell"]
        self.z_anchor = m["z_anchor"]

    def at(self, xs, ys):
        H, W = self.z.shape
        fx = np.clip((np.asarray(xs) - self.x0) / self.c, 0, W - 1.0001)
        fy = np.clip((self.y1 - np.asarray(ys)) / self.c, 0, H - 1.0001)
        c0, r0 = fx.astype(int), fy.astype(int)
        dx, dy = fx - c0, fy - r0
        z = self.z
        return ((z[r0, c0] * (1 - dx) + z[r0, c0 + 1] * dx) * (1 - dy)
                + (z[r0 + 1, c0] * (1 - dx) + z[r0 + 1, c0 + 1] * dx) * dy)


LIDAR_MIN_H = 2.0   # median nDSM below this = no building in the lidar
LIDAR_MIN_PX = 6    # 1 m pixels needed inside the (shrunk) footprint


class Lidar:
    """Height above bare ground (first-return DSM - DTM, 1 m) from fetch_imagery.py, if present."""

    def __init__(self, tag):
        d = DATA / "lidar"
        if not (d / f"{tag}_dsm.npy").exists():
            self.ok = False
            print("no lidar found (run fetch_imagery.py --only lidar); heights stay estimates")
            return
        self.ok = True
        m = json.loads((d / f"{tag}_dsm.json").read_text())
        self.ndsm = np.nan_to_num(np.load(d / f"{tag}_dsm.npy") - np.load(d / f"{tag}_dtm.npy"), nan=0.0)
        self.x0, self.y1 = m["x_min"], m["y_max"]

    def measure(self, g):
        """Percentiles of height inside the footprint, shrunk 1 m so walls, eaves and
        overhanging trees at the edge don't leak in (falls back to the full footprint)."""
        import shapely
        for shrink in (1.0, 0.0):
            p = g.buffer(-shrink) if shrink else g
            if p.is_empty:
                continue
            minx, miny, maxx, maxy = p.bounds
            c0, c1 = int(np.floor(minx - self.x0)), int(np.ceil(maxx - self.x0))
            r0, r1 = int(np.floor(self.y1 - maxy)), int(np.ceil(self.y1 - miny))
            H, W = self.ndsm.shape
            c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, W), min(r1, H)
            if c1 <= c0 or r1 <= r0:
                return None
            cx, cy = np.meshgrid(self.x0 + 0.5 + np.arange(c0, c1), self.y1 - 0.5 - np.arange(r0, r1))
            inside = shapely.contains_xy(p, cx, cy)
            if inside.sum() >= LIDAR_MIN_PX:
                v = self.ndsm[r0:r1, c0:c1][inside]
                return {"p50": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                        "max": float(v.max()), "px": int(inside.sum())}
        return None


def load(tag, name):
    p = LAYERS / tag / f"{name}.geojson"
    return json.loads(p.read_text(encoding="utf-8"))["features"] if p.exists() else []


def project(geom, proj):
    return shp_transform(geom, lambda xy: np.column_stack(proj(xy[:, 0], xy[:, 1])))


def write(tag, name, feats):
    out = PROCESSED / tag / f"{name}.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "crs_note": "local meters from anchor",
                               "features": feats}), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()
    cfg = load_config()
    tag = bbox_tag(args.area)
    proj = to_local(cfg)
    ground = Ground(tag)
    over = json.loads((ROOT / "config" / "campus_heights.json").read_text(encoding="utf-8"))
    fh, parapet = over["floor_height_m"], over["parapet_m"]
    inner_r = cfg["inner_zone_radius_m"]

    # --- buildings: geometry + known heights ------------------------------------
    blds = []
    # OSM first, then Overture footprints OSM lacks (fetch_overture.py); OSM is never replaced
    for f in load(tag, "buildings") + load(tag, "buildings_overture"):
        p = f["properties"]
        g = orient(project(shape(f["geometry"]), proj), 1.0)  # exterior CCW
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty or g.area < 4 or g.geom_type != "Polygon":
            continue
        b = {"osm_id": p["osm_id"], "geom": g, "props": p, "area": g.area, "h": None, "src": None}
        if (h := parse_m(p.get("height"))) and h > 1:
            b["h"] = max(3.0, h - (parse_m(p.get("min_height")) or 0))
            # Overture/Microsoft footprints carry ML-estimated heights, not surveyed tags
            b["src"] = "osm_height" if p.get("footprint_source", "OpenStreetMap") == "OpenStreetMap" else "ml_height"
        elif (lv := parse_m(p.get("building:levels"))) and lv > 0:
            b["h"], b["src"] = lv * LEVEL_H + 1.0, "osm_levels"
        if (o := over["buildings"].get(p["osm_id"])) and (o.get("height_m") or o.get("floors")):
            # hand-set heights win over OSM tags (they exist because the tags were missing or wrong)
            b["h"] = o.get("height_m") or o["floors"] * fh + parapet
            b["src"] = "hand_checked" if o.get("checked") else "hand_guess"
        blds.append(b)

    # --- estimates for the rest ---------------------------------------------------
    known = [b for b in blds if b["h"] is not None]
    tree = STRtree([b["geom"].centroid for b in known]) if known else None
    for b in blds:
        if b["h"] is not None:
            continue
        kind = b["props"].get("building", "yes")
        if b["area"] < SMALL_AREA:
            b["h"], b["src"] = 3.5, "small"
            continue
        near = [known[i]["h"] for i in tree.query(b["geom"].centroid.buffer(NEAR_R))] if tree else []
        if kind in TYPE_H:
            # a known type says more than the neighbors, which here are mostly ML-measured houses
            b["h"], b["src"] = TYPE_H[kind] * jitter(b["osm_id"]), "type_estimate"
        elif len(near) >= NEAR_MIN:
            # untyped: nearby median, but never below what the footprint size suggests
            # (keeps big downtown blocks from shrinking to house height)
            h = max(float(np.median(near)), size_height(b["area"]))
            b["h"], b["src"] = h * jitter(b["osm_id"]), "local_estimate"
        else:
            base = TYPE_H.get(kind) or size_height(b["area"])
            b["h"], b["src"] = base * jitter(b["osm_id"]), "type_estimate"

    # --- measured heights from lidar (wins over everything but hand_checked) ----------
    lidar = Lidar(tag)
    lid_stats = Counter()
    for b in blds:
        b["h_est"], b["src_est"] = b["h"], b["src"]
        b["lidar"] = None
        if lidar.ok is False:
            continue
        m = lidar.measure(b["geom"])
        if m is None:
            lid_stats["too few pixels"] += 1
            continue
        b["lidar"] = m
        if b["src"] == "hand_checked":
            lid_stats["kept hand_checked"] += 1
        elif m["p50"] < LIDAR_MIN_H:
            # nothing stands there in the lidar (flown ~2019-21): likely built later; keep the estimate
            lid_stats["no structure in lidar (kept estimate)"] += 1
        else:
            b["h"], b["src"] = max(2.5, m["p50"]), "lidar"
            lid_stats["lidar"] += 1

    # --- ground, zone, output -------------------------------------------------------
    feats, fails = [], []
    for b in blds:
        g = b["geom"]
        xs, ys = g.exterior.xy
        gz = ground.at(list(xs) + [g.centroid.x], list(ys) + [g.centroid.y])
        base_z = float(gz.min()) - 0.3
        # on slopes keep the uphill wall at least 60% of the building height tall
        roof_z = max(float(gz.mean()) + b["h"], float(gz.max()) + 0.6 * b["h"])
        c = g.centroid
        inner = math.hypot(c.x, c.y) <= inner_r
        p = b["props"]
        if not (2.5 <= b["h"] <= 80):
            fails.append(f"{b['osm_id']} height {b['h']:.1f}")
        if roof_z - float(gz.max()) < 0.6 * b["h"] - 0.01:
            fails.append(f"{b['osm_id']} roof only {roof_z - gz.max():.1f} m above uphill ground")
        feats.append({"type": "Feature", "geometry": mapping(g), "properties": {
            "osm_id": b["osm_id"], "name": over["buildings"].get(b["osm_id"], {}).get("rename") or p.get("name", ""), "building": p.get("building", "yes"),
            "on_campus": p.get("on_campus", False), "inner": inner,
            "height": round(b["h"], 2), "height_source": b["src"],
            "base_z": round(base_z, 2), "roof_z": round(roof_z, 2),
            "ground_min": round(float(gz.min()), 2), "ground_max": round(float(gz.max()), 2),
            "roof_shape": p.get("roof:shape", ""), "area": round(b["area"], 1),
            "footprint_source": p.get("footprint_source", "OpenStreetMap"),
            "landmark": bool(over["buildings"].get(b["osm_id"], {}).get("landmark", False)),
            "height_estimate": round(b["h_est"], 2), "estimate_source": b["src_est"],
            # roof profile from lidar, for stage 9: p90 - p50 hints at a pitched roof, max at a dome or tower
            **({f"lidar_{k}": round(v, 2) for k, v in b["lidar"].items()} if b["lidar"] else {}),
        }})
    write(tag, "buildings", feats)

    # --- other layers: project to local meters (water deduped) ----------------------
    counts = {}
    for name in ("roads", "paths", "railways", "water", "waterways", "green", "parking", "trees", "campus"):
        out, seen = [], set()
        for f in load(tag, name):
            g = project(shape(f["geometry"]), proj)
            if g.geom_type == "Polygon":
                g = orient(g, 1.0)
            if name == "water":
                if g.wkb in seen:
                    continue
                seen.add(g.wkb)
            out.append({"type": "Feature", "geometry": mapping(g), "properties": f["properties"]})
        write(tag, name, out)
        counts[name] = len(out)

    # --- report -------------------------------------------------------------------
    srcs = Counter(f["properties"]["height_source"] for f in feats)
    n = len(feats)
    print(f"buildings: {n}  (inner zone {sum(f['properties']['inner'] for f in feats)}, "
          f"outer {sum(not f['properties']['inner'] for f in feats)})")
    for s, k in srcs.most_common():
        print(f"  {s:15s} {k:5d}  {100*k/n:5.1f}%")
    hs = np.array([f["properties"]["height"] for f in feats])
    print(f"heights: min {hs.min():.1f}  median {np.median(hs):.1f}  p95 {np.percentile(hs,95):.1f}  max {hs.max():.1f} m")
    top = sorted(feats, key=lambda f: -f["properties"]["height"])[:5]
    print("tallest:", [(f["properties"]["name"] or f["properties"]["building"], f["properties"]["height"],
                        f["properties"]["height_source"]) for f in top])
    print("other layers:", counts)
    print("anchor ground z:", ground.z_anchor)
    print("lidar:", dict(lid_stats))
    # how far off were the estimates? (only where lidar replaced them)
    by = {}
    for b in blds:
        if b["src"] == "lidar":
            by.setdefault(b["src_est"], []).append(b["h_est"] - b["h"])
    for s, d in sorted(by.items(), key=lambda t: -len(t[1])):
        d = np.array(d)
        print(f"  {s:15s} n={len(d):5d}  estimate - lidar: median {np.median(d):+5.1f} m, "
              f"typical error {np.median(np.abs(d)):.1f} m")
    named = [b for b in blds if b["props"].get("on_campus") and b["props"].get("name")] + \
            [b for b in blds if over["buildings"].get(b["osm_id"], {}).get("landmark")]
    for b in sorted(named, key=lambda b: -b["h"]):
        print(f"    {b['props']['name'][:42]:42s} guess {b['h_est']:5.1f} -> {b['src']:6s} {b['h']:5.1f} m"
              + (f"  (lidar max {b['lidar']['max']:.1f})" if b["lidar"] else ""))
    if fails:
        raise SystemExit(f"FAILED {len(fails)} checks, e.g. {fails[:5]}")
    print("all building checks passed")


if __name__ == "__main__":
    main()
