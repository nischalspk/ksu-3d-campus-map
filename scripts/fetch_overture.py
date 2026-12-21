"""Stage 2c: fill buildings OpenStreetMap is missing, from Overture Maps.

Overture's building theme combines OSM with ML-traced footprints (Microsoft, Google, Esri).
This reads only the box from Overture's public GeoParquet on S3 (duckdb, anonymous), caches
it, then keeps the non-OSM footprints that do not overlap any OSM building. OSM buildings are
never replaced, so campus names and hand-set heights stay.

Output: data/layers/<tag>/buildings_overture.geojson (lon/lat, same properties as buildings).

    python scripts/fetch_overture.py --area bbox [--release 2026-11-18.0] [--force]
"""
import argparse
import json
from collections import Counter

from shapely import wkt
from shapely.geometry import mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from common import LAYERS, RAW, bbox_tag, get_bbox, load_config

RELEASE = "2026-11-18.0"
OVERLAP = 0.2  # drop an Overture footprint if this share of it (or of the OSM one) overlaps OSM


def download(cfg, area, release, out):
    import duckdb
    s, w, n, e = get_bbox(cfg, area)
    con = duckdb.connect()
    for ext in ("httpfs", "spatial"):
        con.install_extension(ext)
        con.load_extension(ext)
    con.execute("SET s3_region='us-west-2'")
    url = f"s3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*"
    q = f"""
        SELECT id, names.primary AS name, class, subtype, height, num_floors,
               sources[1].dataset AS source, ST_AsText(geometry) AS wkt
        FROM read_parquet('{url}', hive_partitioning=1)
        WHERE bbox.xmin >= {w} AND bbox.xmax <= {e} AND bbox.ymin >= {s} AND bbox.ymax <= {n}
    """
    print(f"querying Overture {release} for the box (reads only matching row groups) ...", flush=True)
    rows = con.execute(q).fetchall()
    cols = ["id", "name", "class", "subtype", "height", "num_floors", "source", "wkt"]
    feats = []
    for r in rows:
        d = dict(zip(cols, r))
        g = wkt.loads(d.pop("wkt"))
        feats.append({"type": "Feature", "geometry": mapping(g), "properties": d})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "release": release, "features": feats}), encoding="utf-8")
    print(f"saved {len(feats)} footprints -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    ap.add_argument("--release", default=RELEASE)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    tag = bbox_tag(args.area)
    raw = RAW / f"overture_buildings_{tag}.geojson"
    if raw.exists() and not args.force:
        print(f"cached: {raw}")
    else:
        download(cfg, args.area, args.release, raw)

    ov = json.loads(raw.read_text(encoding="utf-8"))["features"]
    osm = json.loads((LAYERS / tag / "buildings.geojson").read_text(encoding="utf-8"))["features"]
    campus = json.loads((LAYERS / tag / "campus.geojson").read_text(encoding="utf-8"))["features"]
    ksu = unary_union([shape(f["geometry"]) for f in campus if "kentucky state" in f["properties"]["name"].lower()])

    osm_geoms = [shape(f["geometry"]) for f in osm]
    tree = STRtree(osm_geoms)
    print("Overture sources:", dict(Counter(f["properties"]["source"] for f in ov)))

    kept, drop = [], Counter()
    for f in ov:
        p = f["properties"]
        if p["source"] == "OpenStreetMap":
            drop["already in OSM"] += 1
            continue
        g = shape(f["geometry"])
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty or g.geom_type != "Polygon":
            drop["bad geometry"] += 1
            continue
        clash = False
        for i in tree.query(g):
            o = osm_geoms[i]
            inter = g.intersection(o).area
            if inter > OVERLAP * g.area or inter > OVERLAP * o.area:
                clash = True
                break
        if clash:
            drop["overlaps an OSM building"] += 1
            continue
        props = {"osm_id": f"o{p['id'][:12]}", "building": p.get("class") or p.get("subtype") or "yes",
                 "footprint_source": p["source"],
                 "on_campus": bool(ksu.contains(g.representative_point()))}
        if p.get("height"):
            props["height"] = str(p["height"])
        if p.get("num_floors"):
            props["building:levels"] = str(p["num_floors"])
        if p.get("name"):
            props["name"] = p["name"]
        kept.append({"type": "Feature", "geometry": mapping(g), "properties": props})

    out = LAYERS / tag / "buildings_overture.geojson"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": kept}), encoding="utf-8")
    print(f"kept {len(kept)} new footprints -> {out}")
    print("dropped:", dict(drop))
    print("kept by source:", dict(Counter(f["properties"]["footprint_source"] for f in kept)))
    print("new on KSU campus:", sum(f["properties"]["on_campus"] for f in kept))


if __name__ == "__main__":
    main()
