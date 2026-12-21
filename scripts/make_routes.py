"""Walking and driving network for "Find a Route", from the OpenStreetMap ways in data/raw/osm_full.json.

    python scripts/make_routes.py   ->  web/data/routes.json

Ways that share a point are joined. Long segments are cut every ~12 m so a route can start and end close
to any building. Only the largest connected network of each kind is kept.
"""
import json
import math

from common import DATA, load_config, to_local

WALK, DRIVE_FWD, DRIVE_BACK, STEPS = 1, 2, 4, 8
# driving speed in mph where OpenStreetMap has no limit
MPH = {"motorway": 55, "trunk": 45, "primary": 35, "secondary": 35, "tertiary": 30, "unclassified": 25,
       "residential": 25, "service": 12, "living_street": 10}
WALK_ONLY = {"footway", "path", "steps", "pedestrian", "cycleway", "track"}
NO_WALK = {"motorway", "motorway_link", "trunk", "trunk_link"}
MAX_PIECE = 12.0
OUT = DATA.parent / "web" / "data" / "routes.json"


def main():
    f = to_local(load_config())
    ways = [e for e in json.loads((DATA / "raw" / "osm_full.json").read_text(encoding="utf-8"))["elements"]
            if e.get("type") == "way" and "highway" in e.get("tags", {}) and e.get("geometry")]
    ids, nodes, edges = {}, [], []

    def node(x, y, key):
        if key not in ids:
            ids[key] = len(nodes)
            nodes.append((round(x, 1), round(y, 1)))
        return ids[key]

    for w in ways:
        t = w["tags"]
        kind = t["highway"]
        base = kind.replace("_link", "")
        flags, mph, walk_cost, drive_cost = 0, 0, 1.0, 1.0
        if kind not in NO_WALK and t.get("foot") != "no" and t.get("access") != "no":
            flags |= WALK
            # prefer paths to busy streets
            walk_cost = {"primary": 1.35, "secondary": 1.25, "tertiary": 1.1}.get(base, 1.0)
        if base in MPH and t.get("access") != "no" and t.get("service") != "emergency_access":
            limit = t.get("maxspeed", "").split()
            mph = int(limit[0]) if limit and limit[0].isdigit() else (30 if kind.endswith("_link") else MPH[base])
            oneway = t.get("oneway") == "yes" or t.get("junction") == "roundabout"
            flags |= DRIVE_FWD | (0 if oneway else DRIVE_BACK)
            if t.get("oneway") == "-1":
                flags = (flags & ~DRIVE_FWD) | DRIVE_BACK
            # parking lots and private drives are fine to start or end in, not to cut through
            drive_cost = 3.0 if t.get("access") == "private" else 2.0 if t.get("service") == "parking_aisle" else 1.0
        if kind == "steps":
            flags |= STEPS
        if not flags & (WALK | DRIVE_FWD | DRIVE_BACK):
            continue
        g = [(f(p["lon"], p["lat"]), (round(p["lon"], 7), round(p["lat"], 7))) for p in w["geometry"]]
        for (a, ka), (b, kb) in zip(g, g[1:]):
            n = max(1, math.ceil(math.dist(a, b) / MAX_PIECE))
            prev = node(*a, ka)
            for i in range(1, n + 1):
                x, y = a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n
                cur = node(x, y, kb if i == n else (ka, kb, i))
                edges.append([prev, cur, round(math.dist(nodes[prev], nodes[cur]), 1), flags, mph, walk_cost, drive_cost])
                prev = cur

    def largest(mask):
        parent = list(range(len(nodes)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b, *_rest in (e for e in edges if e[3] & mask):
            parent[root(a)] = root(b)
        size = {}
        for e in edges:
            if e[3] & mask:
                size[root(e[0])] = size.get(root(e[0]), 0) + 1
        best = max(size, key=size.get)
        total = sum(size.values())
        kept = 0
        for e in edges:
            if e[3] & mask:
                if root(e[0]) != best:
                    e[3] &= ~mask
                else:
                    kept += 1
        return kept, total

    # footways drawn a little short of the street they meet: join loose ends within 6 m
    degree = {}
    for e in edges:
        if e[3] & WALK:
            for i in e[:2]:
                degree[i] = degree.get(i, 0) + 1
    cells = {}
    for i in degree:
        cells.setdefault((int(nodes[i][0] // 8), int(nodes[i][1] // 8)), []).append(i)
    joined = {(min(e[:2]), max(e[:2])) for e in edges}
    links = 0
    for i, d in list(degree.items()):
        if d != 1:
            continue
        cx, cy = int(nodes[i][0] // 8), int(nodes[i][1] // 8)
        near = [(math.dist(nodes[i], nodes[j]), j) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                for j in cells.get((cx + dx, cy + dy), []) if j != i and (min(i, j), max(i, j)) not in joined]
        if near and (best := min(near))[0] <= 6.0:
            edges.append([i, best[1], round(best[0], 1), WALK, 0, 1.0, 1.0])
            joined.add((min(i, best[1]), max(i, best[1])))
            links += 1

    walk_kept = largest(WALK)
    drive_kept = largest(DRIVE_FWD | DRIVE_BACK)
    edges = [e for e in edges if e[3] & (WALK | DRIVE_FWD | DRIVE_BACK)]
    used = sorted({i for e in edges for i in e[:2]})
    new = {old: k for k, old in enumerate(used)}
    out = {"nodes": [v for i in used for v in nodes[i]],
           "edges": [[new[a], new[b], d, fl, mph, wc, dc] for a, b, d, fl, mph, wc, dc in edges]}
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"routes: {len(used)} points, {len(edges)} segments, {links} joins; "
          f"walking kept {walk_kept[0]}/{walk_kept[1]}, driving {drive_kept[0]}/{drive_kept[1]}; {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
