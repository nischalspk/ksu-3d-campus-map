"""Stage 2a: download OpenStreetMap data for the box from the Overpass API.

The box is small (a few km), so Overpass is fine here; the guide's Geofabrik + osmium
route is only needed for city-size boxes. The result is cached: re-running does nothing
unless --force is given.

    python scripts/fetch_osm.py --area bbox
"""
import argparse
import json
import sys
import time

import requests

from common import RAW, bbox_tag, get_bbox, load_config

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

QUERY = """
[out:json][timeout:300];
(
  way["building"]({bb});
  relation["building"]({bb});
  way["building:part"]({bb});
  way["highway"]({bb});
  way["railway"]({bb});
  way["natural"~"^(water|wood|scrub|grassland|tree_row|bare_rock|cliff)$"]({bb});
  relation["natural"~"^(water|wood|scrub|grassland)$"]({bb});
  way["waterway"]({bb});
  relation["waterway"]({bb});
  way["water"]({bb});
  way["leisure"~"^(park|pitch|garden|golf_course|playground|track|stadium|sports_centre|nature_reserve)$"]({bb});
  relation["leisure"~"^(park|pitch|garden|golf_course|stadium|nature_reserve)$"]({bb});
  way["landuse"~"^(grass|forest|meadow|recreation_ground|village_green|cemetery|orchard|farmland)$"]({bb});
  relation["landuse"~"^(grass|forest|meadow|recreation_ground|cemetery|farmland)$"]({bb});
  way["amenity"~"^(parking|university|college|school)$"]({bb});
  relation["amenity"~"^(university|college|school)$"]({bb});
  node["natural"="tree"]({bb});
  way["man_made"~"^(bridge|tower|water_tower)$"]({bb});
);
out geom tags;
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    s, w, n, e = get_bbox(cfg, args.area)
    out = RAW / f"osm_{bbox_tag(args.area)}.json"
    if out.exists() and not args.force:
        print(f"cached: {out} ({out.stat().st_size/1e6:.1f} MB)")
        return

    RAW.mkdir(parents=True, exist_ok=True)
    q = QUERY.format(bb=f"{s},{w},{n},{e}")
    headers = {"User-Agent": "campus-3d-map-builder/0.1"}
    last = None
    for url in ENDPOINTS:
        for attempt in range(3):
            try:
                print(f"POST {url} (try {attempt+1})", flush=True)
                r = requests.post(url, data={"data": q}, headers=headers, timeout=360)
                if r.status_code == 200:
                    data = r.json()
                    out.write_text(json.dumps(data), encoding="utf-8")
                    print(f"saved {len(data['elements'])} elements -> {out}")
                    return
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                print(last)
            except (requests.RequestException, ValueError) as ex:
                last = repr(ex)
                print(last)
            time.sleep(10 * (attempt + 1))
    sys.exit(f"Overpass download failed: {last}")


if __name__ == "__main__":
    main()
