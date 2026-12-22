"""Export the map for the browser viewer (web/): binary tiles, terrain heights, trees, textures.

Everything stays in the scene's local frame (metres, x east, y north, z up, z0 = 235 m); the viewer
turns Z-up into Three.js's Y-up with one root group, so no coordinates change here.

  python scripts/export_web.py          (then: run.ps1 web, or python -m http.server -d web 8080)

Output in web/data/:
  manifest.json      tiles, groups, cameras, sun, texture squares, credits
  mesh_<name>.bin    non-indexed triangles: float32 xyz per vertex, then uint8 rgba per vertex.
                     Triangles are sorted into groups by how they are colored:
                       0 = flat color (walls, glass, stone, dome, bridges, steep roof steps, curbs)
                       1 = roof photo (3-inch campus photo with roofs moved onto footprints, NAIP around)
                       2 = ground photo (streets, sidewalks, paths: the same photo as the terrain)
  terrain.bin        float32 heights on a 4 m grid over the lidar terrain (row 0 = north)
  ring_mid.bin / ring_far.bin   indexed horizon rings: float32 xyz, then uint32 triangle indices
  trees.bin          float32 x, y, z, scale, rot per tree, sorted by 500 m tile and kind
  tex_*.webp         the graded aerial layers and the roof photo, at most 4096 px (WebGL-friendly)
  sky.jpg            the Poly Haven sky, tone-mapped to 8-bit (made by scripts/blender/export_sky.py)
"""
import base64
import json
import math
import shutil
import numpy as np
from PIL import Image
from common import DATA, ROOT, load_config

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "web" / "data"
MESH = DATA / "mesh" / "full"
TILE = 500.0
MAX_TEX = 4096
BLOCK_HALF, BLOCK_CELL = 1500.0, 1.0  # walls mask for walking: 3 km square at 1 m

# flat colors (linear RGB), as in build_scene.py
WALL_STOPS = [(0.0, (0.82, 0.78, 0.70)), (0.25, (0.90, 0.88, 0.84)), (0.5, (0.70, 0.66, 0.58)),
              (0.7, (0.62, 0.64, 0.66)), (0.85, (0.74, 0.60, 0.48))]
CAMPUS_STOPS = [(0.0, (0.52, 0.24, 0.17)), (0.4, (0.60, 0.30, 0.21)), (0.75, (0.80, 0.74, 0.62))]
FLAT = {"glass": (0.06, 0.08, 0.11), "bridge": (0.45, 0.45, 0.44), "stone": (0.78, 0.75, 0.68),
        "dome": (0.66, 0.68, 0.66), "roof": (0.40, 0.40, 0.42),
        "paint": (0.78, 0.78, 0.76), "curb": (0.50, 0.49, 0.46),
        "slate": (0.032, 0.034, 0.042), "green": (0.02, 0.17, 0.07),
        "gatebrick": (0.23, 0.075, 0.048), "gateroad": (0.085, 0.087, 0.09), "gatewalk": (0.55, 0.53, 0.48),
        "mulch": (0.075, 0.046, 0.03), "shrub": (0.075, 0.15, 0.035), "bronze": (0.06, 0.045, 0.022), "gold": (0.72, 0.47, 0.05),
        "gymwall": (0.62, 0.64, 0.68),
        "gymroof": (0.235, 0.215, 0.205),
        "gymtrim": (0.38, 0.37, 0.37),
        "gymbrick": (0.24, 0.085, 0.055),
        "win": (0.035, 0.08, 0.17),
        "flagred": (0.5, 0.02, 0.025),
        "flagblue": (0.012, 0.035, 0.2),
        "flaggreen": (0.01, 0.12, 0.045),
        "horse": (0.5, 0.33, 0.08),
        "darkroof": (0.072, 0.07, 0.078),
        "lawn": (0.085, 0.165, 0.038),
        "teal": (0.17, 0.33, 0.32),
        "brownroof": (0.15, 0.078, 0.062),
        "graystone": (0.23, 0.215, 0.185), "copper": (0.19, 0.285, 0.29), "precast": (0.34, 0.235, 0.155), "pebble": (0.36, 0.27, 0.18), "metalroof": (0.2, 0.245, 0.275), "film": (0.62, 0.66, 0.72), "tileroof": (0.125, 0.052, 0.04), "greenmetal": (0.028, 0.11, 0.105), "barnred": (0.30, 0.045, 0.035), "pinkwall": (0.62, 0.52, 0.52), "tunneldark": (0.025, 0.025, 0.03)}   # crosswalk paint, curb stone faces
ROOF_STEP = (0.56, 0.54, 0.50)   # steep roof faces (steps between lidar roof levels)
CURB = (0.50, 0.49, 0.46)        # steep street faces
STREET_MATS = {"asphalt", "sidewalk", "marking", "path"}
# wall textures (Poly Haven, CC0): brick_wall_09 covers 2.01 m, beige_wall_001 3 m; linear means measured
# and stone_brick_wall_001 2.5 m (Hume Hall's rough grey stone, from the reference footage)
BRICK_TILE_M, PLASTER_TILE_M, STONE_TILE_M = 2.01, 3.0, 2.5
BRICK_MEAN = np.array([0.3582, 0.2352, 0.1675], np.float32)
PLASTER_MEAN = np.array([0.3423, 0.2637, 0.1875], np.float32)
STONE_MEAN = np.array([0.0772, 0.0563, 0.0316], np.float32)
# vertex colors store color / (texture mean * gain); each wall material's color is its gain
WALL_GAIN = 5.0
GAINS = {"brick": 5.0, "plaster": 5.0, "stone": 13.0}
WALL_TEX = {"brick": "brick_wall_09", "plaster": "beige_wall_001", "stone": "stone_brick_wall_001"}
# the user's own brick photo (scripts/make_brick_texture.py) replaces the Poly Haven brick when present
USER_BRICK = ROOT / "data" / "textures_user"
if (USER_BRICK / "brick_meta.json").exists():
    _bm = json.loads((USER_BRICK / "brick_meta.json").read_text())
    BRICK_TILE_M, BRICK_MEAN = _bm["tile_m"], np.array(_bm["mean"], np.float32)
    GAINS["brick"] = round(1.79 / float(BRICK_MEAN[0]), 1)
SPEC_MAT = {"brick": 1, "plaster": 2, "stone": 3, "glass": 4}


# Binary arrays go out as base64 text: the artifact host serves only listed types (.txt yes, .bin no),
# and the same files work on the local server. The viewer decodes them on load.
EXT = ".b64.txt"


def furniture():
    p = DATA / "props" / "full" / "furniture.json"
    if not p.exists():
        return None
    out = {}
    gate = json.loads((DATA.parent / "config" / "building_specs.json").read_text(encoding="utf-8"))["_extras"].get("gate")
    clear = None                                       # nothing stands in the rebuilt entrance road or beds
    if gate:
        import shapely
        extras = json.loads((DATA.parent / "config" / "building_specs.json").read_text(encoding="utf-8"))["_extras"]
        court = extras["quattro"]
        clear = shapely.union_all([shapely.Polygon(r) for r in [gate["road"], *gate["beds"], court["plaza"], extras["deck"]["outline"], extras["young"]["clear"], extras["amph"]["clear"]]]
                                  + [shapely.LineString(gate["median"]).buffer(1.0)])
    for i in json.loads(p.read_text()):
        if clear is not None and clear.distance(shapely.Point(i["x"], i["y"])) < 0.5:
            continue
        out.setdefault(i["kind"], []).append([i["x"], i["y"], i["rot"]])
    return out


def info_cards():
    p = DATA / "official" / "info.json"
    if not p.exists():
        return None
    shutil.copy(p, OUT / "info.json")
    return "info.json"


def boundary():
    p = DATA / "official" / "boundary.json"
    if not p.exists():
        return None
    shutil.copy(p, OUT / "boundary.json")
    return "boundary.json"


def features():
    """Fields, courts, ponds and small structures traced from the official map (official_features.py)."""
    p = DATA / "official" / "features.json"
    if not p.exists():
        return None
    shutil.copy(p, OUT / "features.json")
    return "features.json"


def write_bin(name, data: bytes):
    (OUT / name).write_bytes(base64.b64encode(data))


def ramp(stops, t):
    xs = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops])
    return np.column_stack([np.interp(t, xs, cs[:, k]) for k in range(3)])


def export_mesh(name, table_seed, table_campus, spec_mat, spec_rgb):
    d = np.load(MESH / f"{name}.npz")
    v, t, mat, bid = d["verts"].astype(np.float32), d["tris"], d["mat"], d["bid"]
    mats = json.loads((MESH / "manifest.json").read_text())["materials"]
    p = v[t]                                        # (n, 3, 3)
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    nz = nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)
    ok = bid >= 0
    seed = np.where(ok, table_seed[np.maximum(bid, 0)], 0.5)
    campus = np.where(ok, table_campus[np.maximum(bid, 0)], 0.0) > 0.5
    col = np.zeros((len(t), 3), np.float32)
    kind = np.zeros(len(t), np.uint8)
    names = np.array(mats)[mat]
    wall = names == "wall"
    col[wall] = np.where(campus[wall, None], ramp(CAMPUS_STOPS, seed[wall]), ramp(WALL_STOPS, seed[wall]))
    for k, c in FLAT.items():
        col[names == k] = c
    roof = names == "roof"
    steep_roof = roof & (nz < np.where(campus, 0.78, 0.47))   # same cut-offs as the Blender shader
    kind[roof & ~steep_roof] = 1
    col[steep_roof] = ROOF_STEP
    street = np.isin(names, list(STREET_MATS))
    curb = street & (nz < 0.47)
    kind[street & ~curb] = 2
    col[curb] = CURB
    kind[names == "glass"] = 3
    # walls: red-brown ones get the brick texture, the rest plaster. The texture multiplies the
    # building's own color, so its average is divided out first (and WALL_GAIN put back by the material).
    # buildings described in config/building_specs.json (from the footage) set their own color and material
    sm = np.where(ok, spec_mat[np.maximum(bid, 0)], 0)
    has = wall & (sm > 0)
    col[has] = spec_rgb[np.maximum(bid, 0)][has]
    redness = col[:, 0] / np.maximum(col[:, 2], 1e-3)
    brick = wall & np.where(sm > 0, sm == 1, redness > 1.4)
    # the hand-built red walls (gymbrick, gatebrick, barnred) are brick too: they keep their own colour but get the texture
    brick |= np.isin(names, ["gymbrick", "gatebrick", "barnred"]) & (np.abs(nz) < 0.6)
    stone = wall & (sm == 3)
    plaster = wall & ~brick & ~stone
    kind[brick], kind[plaster], kind[stone] = 4, 5, 6
    col[brick] = col[brick] / BRICK_MEAN / GAINS["brick"]
    col[plaster] = col[plaster] / PLASTER_MEAN / GAINS["plaster"]
    col[stone] = col[stone] / STONE_MEAN / GAINS["stone"]

    # texture coordinates on walls: along the wall (metres) and up (metres), per texture tile size
    tri = v[t]
    hn = nrm[:, :2] / np.maximum(np.linalg.norm(nrm[:, :2], axis=1, keepdims=True), 1e-9)
    tang = np.stack([-hn[:, 1], hn[:, 0]], 1)                       # horizontal, along the wall
    along = (tri[:, :, :2] * tang[:, None, :]).sum(-1)               # (n, 3)
    tile = np.select([kind == 4, kind == 6], [BRICK_TILE_M, STONE_TILE_M], PLASTER_TILE_M)[:, None]
    uv = np.stack([along / tile, tri[:, :, 2] / tile], -1).astype(np.float32)
    uv[kind < 4] = 0
    # height above the building's lowest point (0.1 m steps): the viewer darkens the foot of each wall
    base = np.full(max(int(bid.max()) + 1, 1), np.inf, np.float32)
    np.minimum.at(base, np.maximum(bid, 0), np.where(ok, tri[:, :, 2].min(1), np.inf))
    above = tri[:, :, 2] - np.where(ok, base[np.maximum(bid, 0)], -1e3)[:, None]
    aoh = np.clip(above * 10, 0, 255).astype(np.uint8)

    order = np.argsort(kind, kind="stable")
    t, kind, col, uv, aoh = t[order], kind[order], col[order], uv[order], aoh[order]
    pos = v[t].reshape(-1, 3)
    rgba = np.zeros((len(t), 4), np.uint8)
    rgba[:, :3] = np.clip(col * 255 + 0.5, 0, 255)
    rgba[:, 3] = 255
    rgba = np.repeat(rgba, 3, axis=0)
    # layout: xyz float32 and rgba uint8 for every vertex, then, for the wall vertices only (one
    # contiguous run after sorting), uv float32 x2 and height-above-base uint8
    w = np.nonzero(kind >= 4)[0]
    w0, w1 = (int(w[0]) * 3, int(w[-1] + 1) * 3) if len(w) else (0, 0)
    write_bin(f"mesh_{name}{EXT}", pos.astype(np.float32).tobytes() + rgba.tobytes()
              + uv.reshape(-1, 2)[w0:w1].tobytes() + aoh.reshape(-1)[w0:w1].tobytes())
    groups = []
    for k in (0, 1, 2, 3, 4, 5, 6):
        idx = np.nonzero(kind == k)[0]
        if len(idx):
            groups.append([int(idx[0]) * 3, len(idx) * 3, k])
    lo, hi = pos.min(0), pos.max(0)
    return {"name": name, "file": f"mesh_{name}{EXT}", "verts": len(pos), "groups": groups, "walls": [w0, w1],
            "bbox": [*lo.round(1).tolist(), *hi.round(1).tolist()]}


def curvature_drop(x, y, flat_r=3000.0, R=6371000.0):
    d = np.maximum(np.hypot(x, y) - flat_r, 0.0)
    return d * d / (2 * R)


def export_ring(name, step, z0, hole):
    z = np.load(DATA / "dem" / f"ring_{name}.npy")[::step, ::step]
    meta = json.loads((DATA / "dem" / f"ring_{name}.json").read_text())
    n = z.shape[0]; res = meta["res"] * step; half = meta["half"]
    xs = -half + np.arange(n) * res
    X, Y = np.meshgrid(xs, -xs)
    inside = (X > hole[0]) & (X < hole[2]) & (Y > hole[1]) & (Y < hole[3])
    Z = z - z0 - curvature_drop(X, Y) - 4.0 * inside
    idx = np.arange(n * n).reshape(n, n)
    q = np.stack([idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:], idx[:-1, :-1]], axis=-1).reshape(-1, 4)
    q = q[~inside.ravel()[q].all(axis=1)]
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])  # counter-clockwise seen from above
    verts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float32)
    write_bin(f"ring_{name}{EXT}", verts.tobytes() + tris.astype(np.uint32).tobytes())
    return {"file": f"ring_{name}{EXT}", "verts": len(verts), "tris": len(tris), "res": res}


def tree_variants(trees, seed=10):  # same draw as build_scene.tree_variants
    rng = np.random.default_rng(seed)
    u = rng.random(len(trees))
    tall = trees[:, 3] > 1.9
    return np.where(u < 0.12, 2, np.where(tall & (u < 0.7), 1, 0)).astype(np.int32)


def export_trees():
    tr = np.load(DATA / "props" / "full" / "trees.npy").astype(np.float32)
    var = tree_variants(tr)
    ti, tj = np.floor(tr[:, 0] / TILE).astype(int), np.floor(tr[:, 1] / TILE).astype(int)
    order = np.lexsort((var, tj, ti))
    tr, var, ti, tj = tr[order], var[order], ti[order], tj[order]
    groups = []
    key = np.stack([ti, tj, var], 1)
    starts = np.r_[0, np.nonzero((np.diff(key, axis=0) != 0).any(1))[0] + 1]
    ends = np.r_[starts[1:], len(tr)]
    for s, e in zip(starts, ends):
        groups.append([int(s), int(e - s), int(var[s]), int(ti[s]), int(tj[s])])
    write_bin(f"trees{EXT}", tr.tobytes())
    return {"file": f"trees{EXT}", "count": len(tr), "groups": groups, "tile": TILE}


def export_blocked(half=BLOCK_HALF, cell=BLOCK_CELL):
    """1 m bitmask of building footprints around campus, so walking stops at walls (row 0 = north)."""
    from PIL import ImageDraw
    n = int(2 * half / cell)
    img = Image.new("1", (n, n), 0)
    dr = ImageDraw.Draw(img)
    feats = json.loads((DATA / "processed" / "full" / "buildings.geojson").read_text())["features"]
    for f in feats:
        g = f["geometry"]
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            for k, ring in enumerate(poly):
                xy = [((x + half) / cell, (half - y) / cell) for x, y, *_ in ring]
                if len(xy) >= 3:
                    dr.polygon(xy, fill=1 if k == 0 else 0)
    bits = np.packbits(np.asarray(img, np.uint8), axis=1)
    write_bin(f"blocked{EXT}", bits.tobytes())
    return {"file": f"blocked{EXT}", "half": half, "cell": cell, "n": n, "row_bytes": bits.shape[1],
            "share": round(float(np.asarray(img).mean()), 3)}



PLACE_SKIP = {"Guard Shack"}            # too small to be worth a button
PLACE_EXTRA = ["Alumni Stadium"]         # KSU grounds named in the OSM green layer
VIEW_AZ = 135.0                          # look from the south-east: the measured sun (az 109) lights that side


def slug(name):
    return "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-").replace("--", "-")


def roof_outlines(z0):
    """Campus building outlines with their heights, [ridge z, eave z, x0, y0, x1, y1, ...]: the map pins each
    name tag to the top of its building and hides tags that another building stands in front of."""
    from shapely.geometry import shape
    from PIL import ImageDraw
    dsm = np.load(DATA / "lidar" / "full_dsm.npy")
    meta = json.loads((DATA / "lidar" / "full_dsm.json").read_text())

    def lidar_top(poly):              # ridge height: high lidar returns inside the walls (metres above z0)
        x0, y0, x1, y1 = poly.bounds
        c0, r0 = int(x0 - meta["x_min"]), int(meta["y_max"] - y1)
        win = dsm[r0:int(meta["y_max"] - y0) + 1, c0:int(x1 - meta["x_min"]) + 1]
        img = Image.new("1", (win.shape[1], win.shape[0]), 0)
        core = poly.buffer(-1.5)
        for part in getattr(core, "geoms", [core]):
            if not part.is_empty:
                ImageDraw.Draw(img).polygon([(x - meta["x_min"] - c0, meta["y_max"] - y - r0) for x, y, *_ in part.exterior.coords], fill=1)
        z = win[np.asarray(img, bool) & np.isfinite(win)]
        return float(np.percentile(z, 90)) - z0 if z.size else -1e9

    out = []
    for f in json.loads((DATA / "processed" / "full" / "buildings.geojson").read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        if not p.get("on_campus"):
            continue
        g = shape(f["geometry"])
        for poly in getattr(g, "geoms", [g]):
            ring = poly.simplify(1.0).exterior.coords[:-1]
            roof = float(p.get("base_z", z0)) - z0 + float(p.get("height") or 8)
            ridge = max(roof, min(lidar_top(poly), roof + 6))     # pitched roofs rise above the eaves; cap: trees
            out.append([round(ridge, 1), round(roof, 1)] + [round(v, 1) for x, y, *_ in ring for v in (x, y)])
    return out


def walkway_signs(z0):
    """Lettering on the pedestrian walkway (the viewer draws it): both faces, the name on the glazing and
    the university's name on the arch."""
    sw = json.loads((DATA.parent / "config" / "building_specs.json").read_text(encoding="utf-8"))["_extras"].get("skywalk")
    if not sw:
        return []
    (ax, ay), (bx, by) = sw["span"][1], sw["span"][2]
    L = float(np.hypot(bx - ax, by - ay))
    mx, my, z = (ax + bx) / 2, (ay + by) / 2, sw["deck_z_m"] - z0
    out = []
    for s in (1, -1):
        nx, ny = -(by - ay) / L * s, (bx - ax) / L * s
        for lines, up, off, w, h, ink in ((["Mary E. Sias", "Pedestrian Walkway"], 1.5, 1.86, 7.5, 2.3, "#f4f1ea"),
                                          (["KENTUCKY STATE UNIVERSITY"], 4.95, 1.82, 14.0, 1.25, "#f6cf3c")):
            out.append({"lines": lines, "at": [round(mx + nx * off, 2), round(my + ny * off, 2), round(z + up, 2)],
                        "face": [round(nx, 3), round(ny, 3)], "size": [w, h], "ink": ink})
    return out


def gate_signs(z0, ground_at):
    """Lettering on the entrance gate, each a band that follows a curve: the arch and the two name walls."""
    gate = json.loads((DATA.parent / "config" / "building_specs.json").read_text(encoding="utf-8"))["_extras"].get("gate")
    if not gate:
        return []
    from build_meshes import gate_arc
    a, b = (np.array(p, float) for p in gate["towers"])
    u = (b - a) / np.linalg.norm(b - a)
    v = np.array([-u[1], u[0]])
    ia, ib = a + u * gate["tower_size_m"][0] / 2, b - u * gate["tower_size_m"][0] / 2
    g0 = min(ground_at(*p) for p in (a, b))
    out = []
    for s in (-1, 1):                                   # south face reads west to east, north face back again
        path = [[*(ia + (ib - ia) * t + v * s * 0.45), g0 + 5.3 + 1.45 * 4 * t * (1 - t) - 0.22] for t in np.linspace(0.14, 0.86, 17)]
        out.append({"lines": ["KENTUCKY STATE UNIVERSITY"], "path": path[::-s], "h": 0.85, "bg": "#0f3d27", "ink": "#f6cf3c"})
    for pts in gate["walls"]:
        arc = gate_arc(pts)
        base = min(ground_at(*p) for p in arc)
        path = []
        for i, p in enumerate(arc[1:-1], 1):
            d = (arc[i + 1] - arc[i - 1]) / np.linalg.norm(arc[i + 1] - arc[i - 1])
            path.append([*(p + np.array([d[1], -d[0]]) * 0.31), base + 1.22])
        out.append({"lines": ["KENTUCKY STATE UNIVERSITY", "FOUNDED 1886"], "path": path, "h": 1.05,
                    "bg": "#c9c3b6", "ink": "#163426"})
    for s in out:
        s["path"] = [[round(float(c), 2) for c in p] for p in s["path"]]
    return out


def walkway_screens(z0):
    """The enclosed span as [x0, y0, x1, y1, bottom z, top z]: on foot you can't see names through it."""
    sw = json.loads((DATA.parent / "config" / "building_specs.json").read_text(encoding="utf-8"))["_extras"].get("skywalk")
    if not sw:
        return []
    z = sw["deck_z_m"] - z0
    return [[*a, *b, round(z - 1.0, 1), round(z + 3.3, 1)] for a, b in zip(sw["span"][:-1], sw["span"][1:])]


def export_places(z0, ground_at):
    """A 'Go to' view for every named KSU building (and the stadium): the camera sits to the south-east,
    back far enough to frame the building, about 30 degrees above it."""
    from shapely.geometry import shape
    proc = DATA / "processed" / "full"
    items = []
    for f in json.loads((proc / "buildings.geojson").read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        if p.get("on_campus") and p.get("name") and p["name"] not in PLACE_SKIP:
            g = shape(f["geometry"])
            items.append((p["name"], g, float(p.get("base_z", z0)) - z0, float(p.get("height") or 8)))
    for f in json.loads((proc / "green.geojson").read_text(encoding="utf-8"))["features"]:
        if f["properties"].get("name") in PLACE_EXTRA:
            g = shape(f["geometry"]); c = g.representative_point()
            items.append((f["properties"]["name"], g, ground_at(c.x, c.y), 0.0))
    # places the map data lacks, located with the user (config/building_specs.json, _extras.places)
    specs_p = ROOT / "config" / "building_specs.json"
    if specs_p.exists():
        from shapely.geometry import Point
        for pl in json.loads(specs_p.read_text(encoding="utf-8")).get("_extras", {}).get("places", []):
            x, y = pl["xy"]
            items.append((pl["name"], Point(x, y).buffer(pl.get("radius_m", 15)), ground_at(x, y), 0.0))
    places = []
    a = math.radians(VIEW_AZ)
    for name, g, base, h in sorted(items, key=lambda t: t[0]):
        c = g.representative_point() if not g.centroid.within(g) else g.centroid
        x0, y0, x1, y1 = g.bounds
        span = max(x1 - x0, y1 - y0)
        d = float(np.clip(span * 1.5 + h * 2.5 + 30, 70, 320))
        cx, cy = c.x + d * math.sin(a), c.y + d * math.cos(a)
        cz = max(base + h + d * 0.55, ground_at(cx, cy) + 25)
        places.append({"name": name, "id": slug(name), "location": [round(cx, 1), round(cy, 1), round(cz, 1)],
                       "target": [round(c.x, 1), round(c.y, 1), round(base + h * 0.45, 1)], "lens_mm": 32,
                       # where the map label stands: on the roof (or 2 m over a field)
                       "anchor": [round(c.x, 1), round(c.y, 1), round(base + max(h, 0) + 2, 1)]})
    return places


def export_tiles(layer, prefix, n=2):
    """Cut a large layer into n x n tiles at full resolution (WebGL handles several moderate textures
    better than one huge one); each tile is its own square in the photo cascade, finest on top."""
    meta = json.loads((DATA / "imagery" / f"{layer}.json").read_text())
    im = Image.open(DATA / "imagery" / f"{layer}.jpg").convert("RGB")
    px, size = im.size[0] // n, meta["size"] / n
    out = []
    for j in range(n):          # rows, north first
        for i in range(n):
            name = f"{prefix}_{j}{i}.webp"
            im.crop((i * px, j * px, (i + 1) * px, (j + 1) * px)).save(OUT / name, "WEBP", quality=82, method=6)
            out.append({"file": name, "x_min": meta["x_min"] + i * size, "y_min": meta["y_min"] + (n - 1 - j) * size,
                        "size": size, "px": px, "m_per_px": round(size / px, 2)})
    return out


def export_texture(layer, out_name):
    src = DATA / "imagery" / f"{layer}.jpg"
    meta = json.loads((DATA / "imagery" / f"{layer}.json").read_text())
    im = Image.open(src).convert("RGB")
    if max(im.size) > MAX_TEX:
        im = im.resize((MAX_TEX, MAX_TEX), Image.LANCZOS)
    im.save(OUT / out_name, "WEBP", quality=82, method=6)
    return {"file": out_name, "x_min": meta["x_min"], "y_min": meta["y_min"], "size": meta["size"],
            "px": im.size[0], "m_per_px": round(meta["size"] / im.size[0], 2)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.bin"):  # the raw-binary format of the first version
        old.unlink()
    cfg = load_config()
    man = json.loads((MESH / "manifest.json").read_text())
    z0 = man["z0"]
    table = json.loads((MESH / "buildings_table.json").read_text())
    seeds = np.array([r["seed"] for r in table], np.float32) / 65535.0
    campus = np.array([1.0 if r["on_campus"] else 0.0 for r in table], np.float32)

    spec_mat = np.array([SPEC_MAT.get(r.get("wall_mat"), 0) for r in table], np.int32)
    spec_rgb = np.array([r.get("wall_rgb") or (0, 0, 0) for r in table], np.float32)
    meshes = [export_mesh(n, seeds, campus, spec_mat, spec_rgb) for n in man["files"]]
    tri = sum(m["verts"] for m in meshes) // 3
    print(f"meshes: {len(meshes)} files, {tri:,} triangles")

    dm = json.loads((DATA / "dem" / "dem_full.json").read_text())
    z = np.load(DATA / "dem" / "dem_full.npy")[::2, ::2].astype(np.float32) - z0
    write_bin(f"terrain{EXT}", np.ascontiguousarray(z).tobytes())
    cell = dm["cell"] * 2
    terrain = {"file": f"terrain{EXT}", "cols": z.shape[1], "rows": z.shape[0], "cell": cell,
               "x_min": dm["x_min"], "y_max": dm["y_max"]}
    print(f"terrain: {z.shape[1]}x{z.shape[0]} at {cell:g} m")
    t_ext = (dm["x_min"], dm["y_max"] - (z.shape[0] - 1) * cell, dm["x_min"] + (z.shape[1] - 1) * cell, dm["y_max"])
    mid_half = json.loads((DATA / "dem" / "ring_mid.json").read_text())["half"]
    rings = {"mid": export_ring("mid", 3, z0, t_ext), "far": export_ring("far", 2, z0, (-mid_half,) * 2 + (mid_half,) * 2)}
    trees = export_trees()
    print(f"trees: {trees['count']:,} in {len(trees['groups'])} tile groups")
    def ground_at(x, y):  # nearest 4 m terrain sample, local z
        c = int(np.clip(round((x - dm["x_min"]) / cell), 0, z.shape[1] - 1))
        r = int(np.clip(round((dm["y_max"] - y) / cell), 0, z.shape[0] - 1))
        return float(z[r, c])
    places = export_places(z0, ground_at)
    print(f"places: {len(places)} campus views ({', '.join(p['name'] for p in places[:4])}, ...)")
    blocked = export_blocked()
    print(f"walls: {blocked['n']}x{blocked['n']} m footprint mask, {100 * blocked['share']:.1f}% built")

    tex = {"ground": [export_texture(f"{l}_graded" if (DATA / "imagery" / f"{l}_graded.jpg").exists() else l, f"tex_{l}.webp")
                      for l in ("coarse", "medium", "sharp")]}
    if (DATA / "imagery" / "campus_summer.jpg").exists():  # 0.2 m summer ground over campus (pansharpen_ground.py)
        tex["ground"] += export_tiles("campus_summer", "tex_cs")
    roof_top = "campus3in_roofs" if (DATA / "imagery" / "campus3in_roofs.jpg").exists() else "campus3in"
    tex["roof"] = [tex["ground"][1], tex["ground"][2], export_texture(roof_top, "tex_roof.webp")]
    sky = DATA / "web" / "sky.jpg"
    if sky.exists():
        shutil.copy(sky, OUT / "sky.jpg")
    ph = DATA / "assets" / "polyhaven"
    shutil.copy(ph / "jacaranda_tree_leaves_diff_2k.jpg", OUT / "leaves_diff.jpg")
    shutil.copy(ph / "jacaranda_tree_leaves_alpha_2k.png", OUT / "leaves_alpha.png")
    # oak bark and oak / maple leaf branchlets for the close-up trees, drawn by make_tree_textures.py
    gen = DATA / "assets" / "generated"
    for f in ("bark_oak_diff.jpg", "bark_oak_nor_gl.jpg", "oak_leaves_diff.jpg", "oak_leaves_alpha.png",
              "maple_leaves_diff.jpg", "maple_leaves_alpha.png"):
        shutil.copy(gen / f, OUT / f)
    # close-range ground detail (Poly Haven, CC0): only their brightness pattern is used, faded in near
    # the camera, so the aerial photo keeps the colors; size = metres per tile, mean = linear luminance
    detail = {"grass": {"file": "detail_grass.jpg", "size_m": 2.51, "mean": 0.1223},
              "pave": {"file": "detail_pave.jpg", "size_m": 2.08, "mean": 0.0835}}
    shutil.copy(ph / "grass_ground_diff_1k.jpg", OUT / "detail_grass.jpg")
    shutil.copy(ph / "asphalt_01_diff_1k.jpg", OUT / "detail_pave.jpg")
    # what each patch of campus ground is (classify_ground.py) and the paving patterns for it
    # (make_surface_textures.py); the viewer picks the close-range detail per surface
    surfaces = None
    cls_meta = DATA / "imagery" / "ground_classes.json"
    if cls_meta.exists():
        m = json.loads(cls_meta.read_text())
        shutil.copy(DATA / "imagery" / "ground_classes.png", OUT / "ground_classes.png")
        tex_info = json.loads((gen / "surface_textures.json").read_text())
        for k in tex_info.values():
            shutil.copy(gen / k["file"], OUT / k["file"])
        surfaces = {"file": "ground_classes.png", "x_min": m["x_min"], "y_min": m["y_min"], "size": m["size"],
                    "px": m["px"], "classes": m["classes"], **tex_info}
    for key, asset in WALL_TEX.items():  # 1k is plenty: 2 mm per pixel on a 2 m brick tile
        for m in ("diff", "nor_gl", "rough"):
            user = USER_BRICK / f"wall_brick_{m}.jpg"
            if key == "brick" and user.exists():
                shutil.copy(user, OUT / f"wall_{key}_{m}.jpg")
            else:
                shutil.copy(ph / f"{asset}_{m}_1k.jpg", OUT / f"wall_{key}_{m}.jpg")
    sun = json.loads((ROOT / "config" / "sun.json").read_text())
    cams = {k: v for k, v in cfg["cameras"].items() if not k.startswith("_") and "ortho_scale" not in v}
    names = {}
    for r in table:
        if r.get("on_campus") and r.get("name"):
            names[r["name"]] = None
    manifest = {
        "frame": "local metres, x east, y north, z up, z = elevation - 235 m",
        "z0": z0, "meshes": meshes, "terrain": terrain, "rings": rings, "trees": trees, "textures": tex,
        "sky": "sky.jpg" if sky.exists() else None,
        "sky_sun_u": json.loads((DATA / "web" / "sky.json").read_text())["sun_u"] if (DATA / "web" / "sky.json").exists() else None,
        "blocked": blocked,
        "sun": {"azimuth": sun["azimuth_deg"], "elevation": sun["elevation_deg"]},
        "cameras": cams,
        "places": places,
        "walls": {"gains": GAINS},
        "detail": detail,
        "surfaces": surfaces,
        # lamps, benches, bins (street_furniture.py): per kind, [x, y, rotation] rows; the viewer sets heights
        "furniture": furniture(),
        # info cards from the official KSU campus map (build_info_cards.py)
        "info": info_cards(),
        # campus outline from the official map, drawn as a glowing line
        "boundary": boundary(),
        "buildings": roof_outlines(z0),
        "signs": walkway_signs(z0) + gate_signs(z0, ground_at),
        "screens": walkway_screens(z0),
        "features": features(),
        "credits": "Map data © OpenStreetMap contributors · Buildings: Overture Maps / Microsoft · Terrain & lidar: "
                   "USGS 3DEP, KyFromAbove · Imagery: USDA NAIP 2024, KyFromAbove · Sky & leaves: Poly Haven (CC0)",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    # new version stamp on the page's script link: browsers then fetch the new code and data, not a cached copy
    import re, time
    page = ROOT / "web" / "index.html"
    stamp = time.strftime("%Y%m%d-%H%M")
    page.write_text(re.sub(r"main\.js\?v=[\w-]+", f"main.js?v={stamp}", page.read_text(encoding="utf-8")), encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.iterdir()) / 1e6
    print(f"web/data: {size:.0f} MB")
    # tests: groups cover every vertex, colors and positions line up, trees all assigned
    for m in meshes:
        assert sum(g[1] for g in m["groups"]) == m["verts"], m["name"]
        assert len(base64.b64decode((OUT / m["file"]).read_bytes())) == m["verts"] * 16 + (m["walls"][1] - m["walls"][0]) * 9, m["name"]
    assert sum(g[1] for g in trees["groups"]) == trees["count"]


if __name__ == "__main__":
    main()
