"""Stage 2b: split the raw Overpass download into clean layers (GeoJSON, lon/lat).

Layers: buildings, roads, paths, railways, water, waterways, green, parking, trees, campus.
Everything is clipped to the box. Buildings get an `on_campus` flag from the KSU boundary.

    python scripts/split_layers.py --area bbox
"""
import argparse
import json
from collections import Counter

from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box, mapping
from shapely.ops import linemerge, polygonize, unary_union

from common import LAYERS, RAW, bbox_tag, get_bbox, load_config

ROAD_TYPES = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "service", "living_street", "road", "motorway_link", "trunk_link", "primary_link",
    "secondary_link", "tertiary_link",
}
PATH_TYPES = {"footway", "path", "cycleway", "steps", "pedestrian", "track", "bridleway", "corridor"}
GREEN = {
    ("leisure", v) for v in ("park", "pitch", "garden", "golf_course", "playground", "track",
                             "stadium", "sports_centre", "nature_reserve")
} | {
    ("landuse", v) for v in ("grass", "forest", "meadow", "recreation_ground", "village_green",
                             "cemetery", "orchard", "farmland")
} | {("natural", v) for v in ("wood", "scrub", "grassland")}
AREA_WATERWAYS = {"riverbank", "dock"}
LINE_WATERWAYS = {"river", "stream", "canal", "ditch", "drain"}
BUILDING_KEYS = ("building", "height", "min_height", "building:levels", "building:min_level",
                 "roof:shape", "roof:levels", "roof:height", "name", "amenity", "addr:street",
                 "addr:housenumber")


def coords(geom):
    return [(p["lon"], p["lat"]) for p in geom if p]


def way_polygon(el):
    pts = coords(el.get("geometry", []))
    if len(pts) < 4 or pts[0] != pts[-1]:
        return None
    poly = Polygon(pts)
    return poly if poly.is_valid else poly.buffer(0)


def relation_polygon(el):
    """Assemble a multipolygon relation from its member ways (outer minus inner)."""
    rings = {"outer": [], "inner": []}
    for m in el.get("members", []):
        if m.get("type") != "way" or "geometry" not in m:
            continue
        pts = coords(m["geometry"])
        if len(pts) >= 2:
            rings["inner" if m.get("role") == "inner" else "outer"].append(LineString(pts))
    if not rings["outer"]:
        return None
    outer = unary_union(list(polygonize(linemerge(rings["outer"]))))
    if rings["inner"]:
        inner = unary_union(list(polygonize(linemerge(rings["inner"]))))
        outer = outer.difference(inner)
    return outer if not outer.is_empty else None


def area_geom(el):
    if el["type"] == "way":
        return way_polygon(el)
    if el["type"] == "relation":
        return relation_polygon(el)
    return None


def polys(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def feature(geom, props):
    return {"type": "Feature", "geometry": mapping(geom), "properties": props}


def write(name, feats, tag):
    path = LAYERS / tag / f"{name}.geojson"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()

    cfg = load_config()
    s, w, n, e = get_bbox(cfg, args.area)
    clip = box(w, s, e, n)
    tag = bbox_tag(args.area)
    raw = json.loads((RAW / f"osm_{tag}.json").read_text(encoding="utf-8"))
    els = raw["elements"]

    out = {k: [] for k in ("buildings", "building_parts", "roads", "paths", "railways", "water",
                           "waterways", "green", "parking", "trees", "campus")}
    skipped = Counter()

    for el in els:
        t = el.get("tags", {})
        base = {"osm_id": f"{el['type'][0]}{el['id']}"}

        if el["type"] == "node":
            if t.get("natural") == "tree":
                p = Point(el["lon"], el["lat"])
                if clip.contains(p):
                    out["trees"].append(feature(p, {**base, "source": "osm"}))
            continue

        # --- areas -------------------------------------------------------------
        if "building" in t or "building:part" in t:
            g = area_geom(el)
            if g is None:
                skipped["building_bad_geom"] += 1
                continue
            g = g.intersection(clip)
            props = {**base, **{k: t[k] for k in BUILDING_KEYS if k in t}}
            layer = "buildings" if "building" in t else "building_parts"
            if layer == "building_parts":
                props["building:part"] = t["building:part"]
            for p in polys(g):
                out[layer].append(feature(p, props))
            continue

        if t.get("amenity") in ("university", "college", "school"):
            g = area_geom(el)
            for p in polys(g.intersection(clip) if g else None):
                out["campus"].append(feature(p, {**base, "amenity": t["amenity"], "name": t.get("name", "")}))
            continue

        is_water_area = (t.get("natural") == "water" or "water" in t
                         or t.get("waterway") in AREA_WATERWAYS)
        if is_water_area:
            g = area_geom(el)
            for p in polys(g.intersection(clip) if g else None):
                out["water"].append(feature(p, {**base, "water": t.get("water", t.get("waterway", "water")),
                                                "name": t.get("name", "")}))
            continue

        green_kind = next(((k, v) for k, v in t.items() if (k, v) in GREEN), None)
        if green_kind:
            g = area_geom(el)
            for p in polys(g.intersection(clip) if g else None):
                out["green"].append(feature(p, {**base, "kind": f"{green_kind[0]}={green_kind[1]}",
                                                "name": t.get("name", "")}))
            continue

        if t.get("amenity") == "parking":
            g = area_geom(el)
            for p in polys(g.intersection(clip) if g else None):
                out["parking"].append(feature(p, {**base, "parking": t.get("parking", "surface")}))
            continue

        # --- lines -------------------------------------------------------------
        if el["type"] != "way":
            skipped[f"relation_{next(iter(t), 'untagged')}"] += 1
            continue
        pts = coords(el.get("geometry", []))
        if len(pts) < 2:
            continue
        line = LineString(pts).intersection(clip)
        if line.is_empty:
            continue
        lines = [line] if line.geom_type == "LineString" else [g for g in getattr(line, "geoms", []) if g.geom_type == "LineString"]

        hw = t.get("highway")
        if hw in ROAD_TYPES or hw in PATH_TYPES:
            layer = "roads" if hw in ROAD_TYPES else "paths"
            props = {**base, "highway": hw, **{k: t[k] for k in ("name", "lanes", "width", "bridge", "tunnel",
                                                                 "layer", "oneway", "surface") if k in t}}
            out[layer] += [feature(l, props) for l in lines]
        elif "railway" in t and t["railway"] not in ("abandoned", "razed", "proposed"):
            out["railways"] += [feature(l, {**base, "railway": t["railway"]}) for l in lines]
        elif t.get("waterway") in LINE_WATERWAYS:
            out["waterways"] += [feature(l, {**base, "waterway": t["waterway"], "name": t.get("name", "")}) for l in lines]
        elif t.get("natural") == "tree_row":
            out["trees"] += [feature(l, {**base, "source": "osm_tree_row"}) for l in lines]
        else:
            skipped[f"way_{hw or next(iter(t), 'untagged')}"] += 1

    # Flag buildings inside the KSU boundary.
    ksu = [f for f in out["campus"] if "kentucky state" in f["properties"]["name"].lower()]
    from shapely.geometry import shape
    ksu_geom = unary_union([shape(f["geometry"]) for f in ksu]) if ksu else None
    for f in out["buildings"]:
        f["properties"]["on_campus"] = bool(ksu_geom and ksu_geom.contains(shape(f["geometry"]).representative_point()))

    print(f"area={args.area} elements={len(els)}")
    for name, feats in out.items():
        p = write(name, feats, tag)
        print(f"  {name:15s} {len(feats):6d}  -> {p.relative_to(LAYERS.parent.parent)}")

    b = [f["properties"] for f in out["buildings"]]
    print("buildings: "
          f"height tag {sum('height' in p for p in b)}, "
          f"levels tag {sum('building:levels' in p for p in b)}, "
          f"neither {sum('height' not in p and 'building:levels' not in p for p in b)}, "
          f"on KSU campus {sum(p['on_campus'] for p in b)}, "
          f"named {sum('name' in p for p in b)}")
    print("KSU boundary found:", bool(ksu), [f["properties"]["name"] for f in ksu][:3])
    print("building types:", Counter(p["building"] for p in b).most_common(10))
    if skipped:
        print("skipped:", dict(skipped.most_common(10)))


if __name__ == "__main__":
    main()
