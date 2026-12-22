"""Stage 6: spend detail only where the camera goes.

Inner zone (config inner_zone_radius_m around the anchor):
  * buildings with walls, flat roofs and window panes on every floor (glass is its own material)
  * streets as real surfaces draped on the lidar ground: asphalt, raised sidewalks along
    residential-and-up roads, dashed center lines on tertiary-and-up roads, footpaths
Outer area:
  * plain blocks (walls + flat roof), merged into 500 m tiles
  * roads are NOT geometry out here; stage 7 paints them into the ground texture
Everywhere:
  * road bridges as decks spanning between their ends, so the river crossings exist

Blender's Python has no shapely, so all triangulation happens here. Each mesh is an .npz with
  verts float32 (N,3) in local meters, z relative to z0 (manifest)
  tris  int32 (M,3), CCW seen from outside
  mat   uint8 (M,)  material slot, names in manifest["materials"]
  bid   int32 (M,)  building index into buildings_table.json (-1 for non-buildings)

    python scripts/build_meshes.py --area bbox  ->  data/mesh/<tag>/*.npz + manifest.json
"""
import argparse
import json
import math
import zlib
from collections import defaultdict

import numpy as np
import shapely
import shapely.ops
import shapely.prepared
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from common import DATA, bbox_tag, load_config
from process_buildings import Ground, Lidar
from roofs import add_dome, add_hip_roof, dome_from_lidar, roof_shape
from lidar_roofs import RoofField, add_lidar_building

PROC = DATA / "processed"
MESH = DATA / "mesh"
TILE = 500.0
# new materials go at the end, so existing indices in saved meshes keep their meaning
MATERIALS = ["wall", "roof", "glass", "asphalt", "sidewalk", "marking", "path", "bridge", "stone", "dome",
             "paint", "curb",
             "slate", "green",
             "gatebrick", "gateroad", "gatewalk", "mulch", "shrub", "bronze", "gold",
             "gymwall", "gymroof", "gymtrim", "gymbrick", "win", "flagred", "flagblue", "flaggreen", "horse", "darkroof", "lawn", "teal", "brownroof", "graystone", "copper", "precast", "pebble", "metalroof", "film", "tileroof", "greenmetal", "barnred", "pinkwall", "tunneldark"]
M = {n: i for i, n in enumerate(MATERIALS)}

ROAD_W = {"motorway": 14, "trunk": 13, "primary": 12, "secondary": 10, "tertiary": 8, "unclassified": 6,
          "residential": 7, "living_street": 5, "service": 4, "road": 6, "motorway_link": 6,
          "trunk_link": 6, "primary_link": 6, "secondary_link": 6, "tertiary_link": 6}
SIDEWALK_ROADS = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                  "living_street", "primary_link", "secondary_link", "tertiary_link"}
MARKED_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary"}
PATH_W = {"footway": 2.0, "path": 1.8, "cycleway": 2.0, "steps": 2.0, "pedestrian": 4.0, "track": 3.0,
          "bridleway": 2.0, "corridor": 2.0}
LIFT = {"asphalt": 0.30, "sidewalk": 0.45, "marking": 0.33, "path": 0.38}
SIDEWALK_W = 2.0
SEG = 3.0  # densify draped surfaces every 3 m so they follow the ground


class Mesh:
    def __init__(self):
        self.v, self.t, self.m, self.b = [], [], [], []

    def vert(self, x, y, z):
        self.v.append((x, y, z))
        return len(self.v) - 1

    def tri(self, a, b, c, mat, bid=-1):
        self.t.append((a, b, c)); self.m.append(mat); self.b.append(bid)

    def quad(self, a, b, c, d, mat, bid=-1):
        self.tri(a, b, c, mat, bid); self.tri(a, c, d, mat, bid)

    def extend(self, other):
        off = len(self.v)
        self.v += other.v
        self.t += [(a + off, b + off, c + off) for a, b, c in other.t]
        self.m += other.m; self.b += other.b

    def save(self, path, z0):
        if not self.t:
            return 0
        np.savez_compressed(path, verts=(np.array(self.v, np.float64) - (0, 0, z0)).astype(np.float32),
                            tris=np.array(self.t, np.int32), mat=np.array(self.m, np.uint8),
                            bid=np.array(self.b, np.int32))
        return len(self.t)


def triangles(poly):
    """Constrained Delaunay triangles of a polygon (holes respected), each CCW."""
    out = []
    for t in shapely.constrained_delaunay_triangles(poly).geoms:
        (x0, y0), (x1, y1), (x2, y2) = list(t.exterior.coords)[:3]
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(cross) < 1e-3:  # sliver (collinear or near-duplicate points): no area, no direction
            continue
        if cross < 0:
            (x1, y1), (x2, y2) = (x2, y2), (x1, y1)
        out.append(((x0, y0), (x1, y1), (x2, y2)))
    return out


def polys(g):
    if g is None or g.is_empty:
        return []
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 0.05]


# --- buildings --------------------------------------------------------------------
def add_block(mesh, poly, base, roof, bid, wall="wall", roof_mat="roof", flat=True):
    """Walls for every ring edge + flat roof. Rings are oriented so walls face outward.
    flat=False leaves the top open for a pitched roof (walls end at the eave)."""
    for ring in [poly.exterior, *poly.interiors]:
        pts = list(ring.coords)[:-1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
            a, b = mesh.vert(x0, y0, base), mesh.vert(x1, y1, base)
            c, d = mesh.vert(x1, y1, roof), mesh.vert(x0, y0, roof)
            mesh.quad(a, b, c, d, M[wall], bid)
    area = 0.0
    if not flat:
        return area
    for p0, p1, p2 in triangles(poly):
        mesh.tri(mesh.vert(*p0, roof), mesh.vert(*p1, roof), mesh.vert(*p2, roof), M[roof_mat], bid)
        area += abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])) / 2
    return area


def _panel(mesh, x0, y0, x1, y1, zb, zt, out, ux, uy, mat, bid):
    """A vertical rectangle along the wall from (x0,y0) to (x1,y1), `out` metres proud of it."""
    nx, ny = uy * out, -ux * out  # outward (exterior rings are CCW)
    a = mesh.vert(x0 + nx, y0 + ny, zb); b = mesh.vert(x1 + nx, y1 + ny, zb)
    c = mesh.vert(x1 + nx, y1 + ny, zt); d = mesh.vert(x0 + nx, y0 + ny, zt)
    mesh.quad(a, b, c, d, mat, bid)


def _ledge(mesh, x0, y0, x1, y1, z, depth, thick, ux, uy, bid, base_out=0.0):
    """A stone ledge (window sill, roof coping, door canopy): top, front and underside faces."""
    o0, o1 = base_out, base_out + depth
    p = lambda x, y, o, zz: mesh.vert(x + uy * o, y - ux * o, zz)
    s = M["stone"]
    mesh.quad(p(x0, y0, o1, z), p(x1, y1, o1, z), p(x1, y1, o0, z), p(x0, y0, o0, z), s, bid)              # top
    mesh.quad(p(x0, y0, o1, z - thick), p(x1, y1, o1, z - thick), p(x1, y1, o1, z), p(x0, y0, o1, z), s, bid)  # front
    mesh.quad(p(x0, y0, o0, z - thick), p(x1, y1, o0, z - thick), p(x1, y1, o1, z - thick), p(x0, y0, o1, z - thick), s, bid)  # under


# window styles: (window width, height, spacing, panes per bay); "band" = one strip per floor per wall
STYLES = {"punched": (1.3, 1.7, 3.0, 1), "paired": (0.85, 1.8, 3.4, 2), "band": (None, 1.3, None, 0),
          "house": (1.1, 1.25, 3.4, 1), "tall": (1.2, 2.3, 3.0, 1), "none": (None, 1.0, None, 0)}


def load_specs():
    """config/building_specs.json: how particular KSU buildings really look (from the reference footage)."""
    p = DATA.parent / "config" / "building_specs.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def facade_style(props, seed, spec=None):
    if spec and spec.get("windows"):
        return spec["windows"], 3.8
    tall = props["height"] >= 8 or props["on_campus"] or props["building"] not in ("house", "yes", "residential")
    if not tall:
        return "house", 3.0
    # campus and other large buildings: a style per building, fixed by its id so every run agrees
    return ("punched", "punched", "paired", "band")[seed % 4], 3.8


def add_windows(mesh, poly, roof, props, ground, bid, top_fn=None, seed=0, door_toward=None, coping=True, spec=None):
    """Facade detail on the outer walls: window rows on every floor that fits (spread evenly up the
    wall), a stone sill under each window, glass double doors with a canopy on the wall that faces
    `door_toward` (the nearest path or street), and a stone coping along a flat roof's edge.
    Returns the number of window panes."""
    style, floor_h = facade_style(props, seed, spec)
    win_w, win_h, spacing, panes = STYLES[style]
    belts = bool(spec and spec.get("belts"))
    big = style != "house"
    pts = list(poly.exterior.coords)[:-1]
    edges = [((x0, y0), (x1, y1)) for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1])]
    top_at = (lambda x, y: top_fn(x, y)) if top_fn else (lambda x, y: roof)

    # the entrance: the longest wall that faces the nearest path, door centred on the closest point
    door = None
    door_w, door_h = (2.6, 2.6) if big else (1.0, 2.1)
    if door_toward is not None and poly.area > 60:
        cx, cy = poly.centroid.x, poly.centroid.y
        tx, ty = door_toward
        dl = math.hypot(tx - cx, ty - cy) or 1
        best = None
        for i, ((x0, y0), (x1, y1)) in enumerate(edges):
            L = math.hypot(x1 - x0, y1 - y0)
            if L < door_w + 2.0:
                continue
            ux, uy = (x1 - x0) / L, (y1 - y0) / L
            face = (uy * (tx - cx) - ux * (ty - cy)) / dl  # outward normal . direction to the path
            score = face * min(L, 15)
            if face > 0.3 and (best is None or score > best[0]):
                s = (tx - x0) * ux + (ty - y0) * uy
                best = (score, i, float(np.clip(s, door_w / 2 + 1.0, L - door_w / 2 - 1.0)))
        if best:
            door = best[1:]

    n_win = 0
    for i, ((x0, y0), (x1, y1)) in enumerate(edges):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1.5:
            continue
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        mx, my = x0 + ux * L / 2, y0 + uy * L / 2

        def rows_at(g, top):  # window bottoms, one per floor that fits under the wall top
            n_floors = max(0, int((top - g - 0.9) // floor_h) + 1)
            return [g + 0.95 + f * floor_h for f in range(n_floors) if g + 0.95 + f * floor_h + win_h < top - 0.45]
        door_span = None
        if door and door[0] == i:
            s = door[1]
            door_span = (s - door_w / 2 - 0.4, s + door_w / 2 + 0.4)
            dx0, dy0 = x0 + ux * (s - door_w / 2), y0 + uy * (s - door_w / 2)
            dx1, dy1 = x0 + ux * (s + door_w / 2), y0 + uy * (s + door_w / 2)
            gd = float(ground.at([x0 + ux * s], [y0 + uy * s])[0])
            _panel(mesh, dx0, dy0, dx1, dy1, gd, gd + door_h, 0.07, ux, uy, M["glass"], bid)
            if big:  # canopy over the doors
                cw = door_w / 2 + 0.9
                _ledge(mesh, x0 + ux * (s - cw), y0 + uy * (s - cw), x0 + ux * (s + cw), y0 + uy * (s + cw),
                       gd + door_h + 0.45, 1.6, 0.22, ux, uy, bid)

        if belts and L >= 2.0:
            # light stone bands along each floor line (Carl M. Hill Student Center)
            gb = float(np.max(ground.at([x0, mx, x1], [y0, my, y1])))
            tb = min(top_at(x0 + ux * 0.5, y0 + uy * 0.5), top_at(mx, my), top_at(x1 - ux * 0.5, y1 - uy * 0.5))
            zf = gb + floor_h - 0.2
            while zf < tb - 1.0:
                _ledge(mesh, x0, y0, x1, y1, zf + 0.35, 0.05, 0.45, ux, uy, bid, base_out=-0.01)
                zf += floor_h
        if style == "none":
            pass
        elif style == "band":
            if L < 4.0:
                continue
            g = float(np.max(ground.at([x0, mx, x1], [y0, my, y1])))  # bands stay level: start above the highest ground
            for f, zb in enumerate(rows_at(g, min(top_at(x0 + ux, y0 + uy), top_at(mx, my), top_at(x1 - ux, y1 - uy)))):
                a0, a1 = 0.7, L - 0.7
                spans = [(a0, a1)]
                if f == 0 and door_span:  # leave the entrance clear on the ground floor
                    spans = [(a0, door_span[0]), (door_span[1], a1)]
                for s0, s1 in spans:
                    if s1 - s0 < 1.0:
                        continue
                    px0, py0, px1, py1 = x0 + ux * s0, y0 + uy * s0, x0 + ux * s1, y0 + uy * s1
                    _panel(mesh, px0, py0, px1, py1, zb, zb + win_h, 0.06, ux, uy, M["glass"], bid)
                    _ledge(mesh, px0, py0, px1, py1, zb - 0.02, 0.10, 0.12, ux, uy, bid)
                    n_win += 1
        else:
            n = int((L - 0.8) // spacing)
            if n < 1:
                continue
            for k in range(n):
                s = (k + 0.5) * L / n
                bay = (s - win_w * panes / 2 - 0.15 * (panes - 1), s + win_w * panes / 2 + 0.15 * (panes - 1))
                bx, by = x0 + ux * s, y0 + uy * s
                for f, zb in enumerate(rows_at(float(ground.at([bx], [by])[0]), top_at(bx, by))):
                    if f == 0 and door_span and bay[1] > door_span[0] and bay[0] < door_span[1]:
                        continue
                    for p in range(panes):
                        c = s + (p - (panes - 1) / 2) * (win_w + 0.3)
                        px0, py0 = x0 + ux * (c - win_w / 2), y0 + uy * (c - win_w / 2)
                        px1, py1 = x0 + ux * (c + win_w / 2), y0 + uy * (c + win_w / 2)
                        _panel(mesh, px0, py0, px1, py1, zb, zb + win_h, 0.06, ux, uy, M["glass"], bid)
                        n_win += 1
                    if big:
                        sx0, sx1 = bay[0] - 0.1, bay[1] + 0.1
                        _ledge(mesh, x0 + ux * sx0, y0 + uy * sx0, x0 + ux * sx1, y0 + uy * sx1, zb - 0.02,
                               0.12, 0.12, ux, uy, bid)

        if coping and big and L >= 1.0:
            # stone coping along the roof edge, in 3 m pieces so it follows a lidar roof's varying edge
            k = max(1, int(math.ceil(L / 3.0)))
            for j in range(k):
                s0, s1 = j * L / k, (j + 1) * L / k
                sm = (s0 + s1) / 2
                zt = top_at(x0 + ux * sm, y0 + uy * sm)
                _ledge(mesh, x0 + ux * s0, y0 + uy * s0, x0 + ux * s1, y0 + uy * s1, zt + 0.12, 0.10, 0.42, ux, uy, bid,
                       base_out=-0.02)
    return n_win


def add_ridge_roof(mesh, eave, ridge, z, rise, bid):
    """A hipped roof on a rectangle: eave corners A, B, C, D (A-B and C-D are the ends), ridge ends near AB and CD."""
    a, b, c, d = [(x, y, z) for x, y in eave]
    r1, r2 = [(x, y, z + rise) for x, y in ridge]
    for face in ((a, b, r1), (b, c, r2), (b, r2, r1), (c, d, r2), (d, a, r1), (d, r1, r2)):
        (x0, y0, _), (x1, y1, _), (x2, y2, _) = face
        if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) < 0:     # every face looks up
            face = (face[0], face[2], face[1])
        mesh.tri(*[mesh.vert(*v) for v in face], M["slate"], bid)


def add_stack(mesh, x, y, h, r0, r1, ground, bid, n=20):
    """A tapering brick chimney (wall material, so it gets the brick texture) with a stone cap."""
    g = float(ground.at([x], [y])[0])
    zb, zt = g - 0.5, g + h
    ring = lambda r, z: [mesh.vert(x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n), z)
                         for k in range(n)]
    lo, hi = ring(r0, zb), ring(r1, zt - 0.6)
    for k in range(n):
        mesh.quad(lo[k], lo[(k + 1) % n], hi[(k + 1) % n], hi[k], M["wall"], bid)
    cap_lo, cap_hi = ring(r1 + 0.12, zt - 0.6), ring(r1 + 0.12, zt)
    for k in range(n):
        mesh.quad(cap_lo[k], cap_lo[(k + 1) % n], cap_hi[(k + 1) % n], cap_hi[k], M["stone"], bid)
    c = mesh.vert(x, y, zt - 0.3)  # the flue: a dark ring dipping inward
    for k in range(n):
        mesh.tri(cap_hi[k], cap_hi[(k + 1) % n], c, M["glass"], bid)


def add_footbridge(mesh, line, ground, above, width, height):
    """An enclosed footbridge along a bridge=yes footway: glass sides, a grey roof and underside.
    The deck sits `above` metres over the lowest ground under it, and never below the ends' ground."""
    pts = list(line.coords)
    xs = np.linspace(pts[0][0], pts[-1][0], 12); ys = np.linspace(pts[0][1], pts[-1][1], 12)
    gs = ground.at(xs, ys)
    z = float(max(gs.min() + above, gs[0] + 1.0, gs[-1] + 1.0))
    for (x0, y0), (x1, y1) in zip([p[:2] for p in pts[:-1]], [p[:2] for p in pts[1:]]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.3:
            continue
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        nx, ny = uy * width / 2, -ux * width / 2
        v = lambda sx, sy, zz: mesh.vert(sx, sy, zz)
        a, b = (x0 + nx, y0 + ny), (x1 + nx, y1 + ny)   # right side
        c, d = (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)   # left side
        mesh.quad(v(*a, z), v(*b, z), v(*b, z + height), v(*a, z + height), M["glass"])
        mesh.quad(v(*c, z), v(*d, z), v(*d, z + height), v(*c, z + height), M["glass"])
        mesh.quad(v(*a, z + height), v(*b, z + height), v(*c, z + height), v(*d, z + height), M["bridge"])  # roof
        mesh.quad(v(*d, z), v(*c, z), v(*b, z), v(*a, z), M["stone"])                                      # underside


def add_box(mesh, p0, p1, width, height, side, top=None, under=None):
    """A beam of rectangular section from p0 to p1 (x, y, z of the middle of its underside)."""
    a, b = np.array(p0, float), np.array(p1, float)
    d = b - a
    if np.linalg.norm(d) < 0.05:
        return
    n = np.array([-d[1], d[0], 0.0])
    n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-6 else np.array([1.0, 0.0, 0.0])
    w, up = n * width / 2, np.array([0.0, 0.0, height])
    quad_facing(mesh, [a + w, b + w, b + w + up, a + w + up], n, side)
    quad_facing(mesh, [a - w, b - w, b - w + up, a - w + up], -n, side)
    quad_facing(mesh, [a - w + up, b - w + up, b + w + up, a + w + up], (0, 0, 1), side if top is None else top)
    quad_facing(mesh, [a - w, b - w, b + w, a + w], (0, 0, -1), side if under is None else under)
    quad_facing(mesh, [a - w, a + w, a + w + up, a - w + up], -d, side)
    quad_facing(mesh, [b - w, b + w, b + w + up, b - w + up], d, side)


def add_post(mesh, x, y, z0, z1, r, mat, n=10):
    ring = [(x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    for k in range(n):
        (ax, ay), (bx, by) = ring[k], ring[(k + 1) % n]
        quad_facing(mesh, [(ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)], (ax + bx - 2 * x, ay + by - 2 * y, 0), mat)


def along(line, step):
    """Points about `step` apart along a line, both ends included."""
    n = max(1, round(line.length / step))
    return [line.interpolate(k / n, normalized=True).coords[0] for k in range(n + 1)]


def add_crosswalk_tunnel(mesh, spec, ground):
    """The Crosswalk Tunnel under East Main Street (opened 1952): the road already hides the tunnel itself, so
    the two ends are built as the official map draws them: a walled, dark-floored ramp on the south side
    and a walled stair on the north side, pale pink-cream concrete walls and a rail at the open end."""
    gz = lambda x, y: float(ground.at([x], [y])[0])

    def well(a, b, width, h_a, h_b, steps, cap=False):
        """A walled trench from a (the tunnel mouth, walls h_a high) to b (the open end, walls h_b)."""
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        hw = width / 2
        za, zb = gz(*a), gz(*b)
        fa, fb = za + 0.06, zb + 0.06

        def at(pt, off, z):
            q = pt + n * off
            return (q[0], q[1], z)

        # dark floor (a ramp or the stair treads), then pale strips for the stair nosings
        mesh.quad(*(mesh.vert(*c) for c in (at(a, -hw, fa), at(a, hw, fa), at(b, hw, fb), at(b, -hw, fb))), M["tunneldark"])
        if steps:
            for k in range(1, steps + 1):
                t = k / (steps + 1)
                q0, q1 = a + u * L * t, a + u * (L * t + 0.22)
                zz = fa + (fb - fa) * t + 0.02
                mesh.quad(*(mesh.vert(*c) for c in (at(q0, -hw, zz), at(q0, hw, zz), at(q1, hw, zz), at(q1, -hw, zz))), M["pinkwall"])
        for s in (-1, 1):                               # side walls, 0.3 m thick, leaning with the slope
            inner, outer = s * hw, s * (hw + 0.3)
            ha, hb = za + h_a, zb + h_b
            quad_facing(mesh, [at(a, inner, fa - 0.4), at(b, inner, fb - 0.4), at(b, inner, hb), at(a, inner, ha)], (-s * n[0], -s * n[1], 0), M["pinkwall"])
            quad_facing(mesh, [at(a, outer, fa - 0.4), at(b, outer, fb - 0.4), at(b, outer, hb), at(a, outer, ha)], (s * n[0], s * n[1], 0), M["pinkwall"])
            quad_facing(mesh, [at(a, inner, ha), at(b, inner, hb), at(b, outer, hb), at(a, outer, ha)], (0, 0, 1), M["pinkwall"])
            quad_facing(mesh, [at(a, inner, fa - 0.4), at(a, outer, fa - 0.4), at(a, outer, ha), at(a, inner, ha)], (-u[0], -u[1], 0), M["pinkwall"])
        if cap:                                         # a closed back wall at the stair's far end
            hb = zb + h_b
            quad_facing(mesh, [at(b, -hw, fb - 0.4), at(b, hw, fb - 0.4), at(b, hw, hb), at(b, -hw, hb)], (-u[0], -u[1], 0), M["pinkwall"])
            quad_facing(mesh, [at(b, -hw, hb), at(b, hw, hb), at(b, hw, hb), at(b, -hw, hb)], (0, 0, 1), M["pinkwall"])
        # the dark opening of the tunnel across the mouth
        quad_facing(mesh, [at(a, -hw, fa), at(a, hw, fa), at(a, hw, za + h_a * 0.8), at(a, -hw, za + h_a * 0.8)], (u[0], u[1], 0), M["tunneldark"])
        return a, b, u, n, hw, zb

    r = spec["ramp"]
    a, b, u, n, hw, zb = well(r["mouth"], r["end"], r["width_m"], r["wall_m"], 0.35, 0)
    for off in np.linspace(-hw - 0.15, hw + 0.15, 5):
        q = b + n * off
        add_post(mesh, q[0], q[1], zb, zb + 1.0, 0.04, M["curb"], 6)
    add_box(mesh, (*(b + n * (-hw - 0.15)), zb + 1.0), (*(b + n * (hw + 0.15)), zb + 1.0), 0.07, 0.07, M["curb"])
    st = spec["stair"]
    well(st["mouth"], st["end"], st["width_m"], st["wall_m"], 0.9, st["steps"], cap=True)


def add_skywalk(mesh, spec, paths, buildings, road_lines, ground, width=3.2, room=3.0):
    """The pedestrian walkway over East Main Street as one structure with one level deck: an enclosed
    span from the glass stair tower across the road, open walks with railings and a canopy on to the
    buildings, concrete columns and the stair down."""
    z, half = spec["deck_z_m"], width / 2
    span = shapely.LineString(spec["span"])
    walks = [g for g, p in paths if p["osm_id"] in spec["walks"]]
    solid = shapely.union_all([g for g, _ in buildings])
    deck = shapely.union_all([g.buffer(half, cap_style="square", join_style="mitre") for g in [span, *walks]])

    # deck: a concrete girder under a paved floor
    for p in polys(deck):
        for tri in triangles(shapely.segmentize(p, SEG)):
            quad_facing_tri = [mesh.vert(x, y, z) for x, y in tri]
            mesh.tri(*quad_facing_tri, M["path"])
            mesh.tri(*[mesh.vert(x, y, z - 1.0) for x, y in tri[::-1]], M["stone"])
        for ring in [p.exterior, *p.interiors]:
            pts = list(ring.coords)
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                mid = Point((ax + bx) / 2, (ay + by) / 2)
                out = np.array([by - ay, ax - bx, 0.0])
                if deck.contains(Point(mid.x + out[0] / np.linalg.norm(out) * 0.05, mid.y + out[1] / np.linalg.norm(out) * 0.05)):
                    out = -out
                quad_facing(mesh, [(ax, ay, z - 1.0), (bx, by, z - 1.0), (bx, by, z), (ax, ay, z)], out, M["stone"])

    # railings round the open walks
    closed = shapely.union_all([span.buffer(half + 0.3, cap_style="square"), solid.buffer(0.2)])
    for p in polys(deck):
        for ring in [p.exterior, *p.interiors]:
            for part in getattr(shapely.LineString(ring.coords).difference(closed), "geoms",
                                [shapely.LineString(ring.coords).difference(closed)]):
                if part.is_empty or part.length < 0.5:
                    continue
                pts = list(part.coords)
                for a, b in zip(pts[:-1], pts[1:]):
                    seg = shapely.LineString([a, b])
                    q = along(seg, 1.5)
                    for x, y in q:
                        add_post(mesh, x, y, z, z + 1.1, 0.05, M["curb"], 6)
                    add_box(mesh, (*a, z + 1.05), (*b, z + 1.05), 0.1, 0.1, M["curb"])
                    add_box(mesh, (*a, z + 0.15), (*b, z + 0.15), 0.05, 0.8, M["dome"])

    # canopy over the main walk on the Hathaway side
    for g, p in paths:
        if p["osm_id"] not in ("w817727241", "w817727244", "w817727245"):
            continue
        open_part = g.difference(solid.buffer(0.5))
        for part in getattr(open_part, "geoms", [open_part]):
            if part.is_empty or part.length < 2:
                continue
            q = along(part, 4.0)
            for (ax, ay), (bx, by) in zip(q[:-1], q[1:]):
                add_box(mesh, (ax, ay, z + 2.9), (bx, by, z + 2.9), width + 0.4, 0.18, M["curb"], top=M["dome"])
                L = math.hypot(bx - ax, by - ay)
                nx, ny = (ay - by) / L * (half - 0.15), (bx - ax) / L * (half - 0.15)
                for s in (1, -1):
                    add_post(mesh, ax + s * nx, ay + s * ny, z, z + 2.9, 0.08, M["curb"], 6)

    # concrete columns: both sides of the road, and along the walks (never in a road or a building)
    roads = shapely.union_all(road_lines)
    spots = [spec["span"][1], spec["span"][2]] + [q for g in walks for q in along(g, 11.0)]
    placed = []
    for x, y in spots:
        pt = Point(x, y)
        gz = float(ground.at([x], [y])[0])
        if z - 1.0 - gz < 1.5 or solid.contains(pt) or roads.distance(pt) < 8 or any(pt.distance(o) < 4 for o in placed):
            continue
        placed.append(pt)
        add_post(mesh, x, y, gz - 0.5, z - 1.0, 0.6, M["stone"])

    # the enclosed span: glazed grey panels between slim mullions, a roof, and the green arch above
    pts = spec["span"]
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        nx, ny = (a[1] - b[1]) / L, (b[0] - a[0]) / L
        for s in (1, -1):
            oa = (a[0] + s * nx * half, a[1] + s * ny * half)
            ob = (b[0] + s * nx * half, b[1] + s * ny * half)
            add_box(mesh, (*oa, z), (*ob, z), 0.12, room, M["curb"])
            for x, y in along(shapely.LineString([oa, ob]), 0.9):
                add_box(mesh, (x + s * nx * 0.09, y + s * ny * 0.09, z), (x + s * nx * 0.2, y + s * ny * 0.2, z), 0.14, room, M["dome"])
            add_box(mesh, (*oa, z - 0.75), (*ob, z - 0.75), 0.25, 0.75, M["dome"])
        add_box(mesh, (*a, z + room), (*b, z + room), width + 0.5, 0.25, M["dome"])
    a, b = np.array(pts[1], float), np.array(pts[2], float)     # the arch spans the road itself
    u = (b - a) / np.linalg.norm(b - a)
    nrm = np.array([-u[1], u[0]])
    for s in (1, -1):
        rib = lambda t: (*(a + (b - a) * t + s * nrm * (half + 0.05)), z + room + 0.55 + 1.0 * math.sin(math.pi * t))
        for k in range(16):
            add_box(mesh, rib(k / 16), rib((k + 1) / 16), 0.22, 0.22, M["green"])
        for t in (0.02, 0.27, 0.73, 0.98):
            x, y, top = rib(t)
            add_post(mesh, x, y, z + room, top + 0.1, 0.09, M["green"], 6)

    for a, b in spec.get("stairs", []):                          # the stair down to the sidewalk
        a, b = np.array(a, float), np.array(b, float)
        gz = float(ground.at([b[0]], [b[1]])[0])
        n = max(2, int((z - gz) / 0.28))
        u = (b - a) / np.linalg.norm(b - a)
        side = np.array([-u[1], u[0]]) * 1.05
        for k in range(n):
            p0, p1 = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
            top = z - (z - gz) * (k + 1) / n
            add_box(mesh, (*p0, top - 0.3), (*p1, top - 0.3), 2.0, 0.3, M["stone"])
        for s in (1, -1):
            add_box(mesh, (*(a + s * side), z + 0.9), (*(b + s * side), gz + 0.9), 0.1, 0.1, M["curb"])
            for k in range(0, n + 1, 4):
                p = a + (b - a) * k / n + s * side
                top = z - (z - gz) * k / n
                add_post(mesh, p[0], p[1], top - 0.2, top + 0.95, 0.05, M["curb"], 6)
        m = a + (b - a) * 0.55
        add_post(mesh, m[0], m[1], float(ground.at([m[0]], [m[1]])[0]) - 0.5, z - (z - gz) * 0.55 - 0.3, 0.35, M["stone"])

    # the stair tower: pale frames over its glass, and a curved cap with a green rim
    tw = spec["tower"]
    ring = next(g for g, p in buildings if p["osm_id"] == tw["osm_id"]).simplify(1.0).exterior
    ring = shapely.geometry.polygon.orient(shapely.Polygon(ring), 1.0)
    cs = list(ring.exterior.coords)
    top = tw["top_z_m"]
    low = float(min(ground.at([c[0] for c in cs], [c[1] for c in cs]))) - 0.3
    for (ax, ay), (bx, by) in zip(cs[:-1], cs[1:]):
        L = math.hypot(bx - ax, by - ay)
        out = np.array([(by - ay) / L, (ax - bx) / L, 0.0])
        o = out[:2] * 0.12
        quad_facing(mesh, [(ax, ay, z + room), (bx, by, z + room), (bx, by, top), (ax, ay, top)], out, M["glass"])
        for x, y in along(shapely.LineString([(ax, ay), (bx, by)]), 2.2):
            add_box(mesh, (x + o[0] * 0.3, y + o[1] * 0.3, low), (x + o[0] * 1.6, y + o[1] * 1.6, low), 0.14, top - low, M["dome"])
        for h in np.arange(low + 3.0, top, 2.9):
            add_box(mesh, (ax + o[0], ay + o[1], h), (bx + o[0], by + o[1], h), 0.16, 0.14, M["dome"])
        add_post(mesh, ax, ay, low, top, 0.45, M["dome"])
    for p, h, t, mat in ((ring.buffer(1.0), top, 0.3, "green"), (ring.buffer(0.5), top + 0.3, 0.35, "dome")):
        for tri in triangles(p):
            mesh.tri(*[mesh.vert(x, y, h + t) for x, y in tri], M[mat])
            mesh.tri(*[mesh.vert(x, y, h) for x, y in tri[::-1]], M[mat])
        e = list(shapely.geometry.polygon.orient(p, 1.0).exterior.coords)
        for (ax, ay), (bx, by) in zip(e[:-1], e[1:]):
            quad_facing(mesh, [(ax, ay, h), (bx, by, h), (bx, by, h + t), (ax, ay, h + t)], (by - ay, ax - bx, 0), M[mat])


def add_shrub(mesh, x, y, z, r, n=8):
    """A clipped round shrub: a low dome of facets."""
    rings = [(r, 0.0), (r * 0.92, r * 0.45), (r * 0.55, r * 0.85), (0.02, r * 1.0)]
    for (r0, h0), (r1, h1) in zip(rings[:-1], rings[1:]):
        for k in range(n):
            a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            pts = [(x + r0 * math.cos(a), y + r0 * math.sin(a), z + h0), (x + r0 * math.cos(b), y + r0 * math.sin(b), z + h0),
                   (x + r1 * math.cos(b), y + r1 * math.sin(b), z + h1), (x + r1 * math.cos(a), y + r1 * math.sin(a), z + h1)]
            quad_facing(mesh, pts, (math.cos((a + b) / 2), math.sin((a + b) / 2), 0.5), M["shrub"])


def gate_arc(pts, n=14):
    """Points along the curve through the three traced points of a name wall."""
    p0, pm, p2 = (np.array(p, float) for p in pts)
    c = 2 * pm - (p0 + p2) / 2
    return [(1 - t) ** 2 * p0 + 2 * t * (1 - t) * c + t ** 2 * p2 for t in np.linspace(0, 1, n + 1)]


def add_gate(mesh, spec, ground):
    """The campus entrance over University Drive: two brick towers, the arched green truss (the viewer
    letters it), the two curved name walls in their planting beds, the median and the sidewalks."""
    a, b = (np.array(p, float) for p in spec["towers"])
    u = (b - a) / np.linalg.norm(b - a)                 # along the arch
    v = np.array([-u[1], u[0]])                         # through the gate, toward campus
    wide, deep = spec["tower_size_m"]
    top = spec["tower_height_m"]
    g0 = min(float(ground.at([p[0]], [p[1]])[0]) for p in (a, b))

    def block(c, along_u, across_v, z0, z1, mat, off_u=0.0, off_v=0.0):
        m = c + u * off_u + v * off_v
        add_box(mesh, (*(m - u * along_u / 2), z0), (*(m + u * along_u / 2), z0), across_v, z1 - z0, M[mat])

    for c in (a, b):
        pier = (wide - 1.6) / 2
        for s in (-1, 1):                               # two piers leave a walk-through opening
            block(c, pier, deep, g0 - 0.4, g0 + 2.6, "gatebrick", off_u=s * (0.8 + pier / 2))
            for h in (0.0, 0.9, 1.8):                   # stone courses
                block(c, pier + 0.08, deep + 0.08, g0 + h, g0 + h + 0.16, "stone", off_u=s * (0.8 + pier / 2))
        block(c, 1.9, deep + 0.1, g0 + 2.6, g0 + 2.95, "stone")            # lintel
        block(c, wide, deep, g0 + 2.95, g0 + top - 0.75, "gatebrick")
        block(c, wide + 0.12, deep + 0.12, g0 + 3.55, g0 + 3.75, "stone")
        for s in (-1, 1):                               # pale panel and medallion, both faces
            block(c, wide * 0.6, 0.1, g0 + 3.95, g0 + top - 0.85, "stone", off_v=s * (deep / 2 + 0.04))
            face = c + v * s * (deep / 2 + 0.11)
            z, r = g0 + (3.95 + top - 0.85) / 2, 0.62
            for k in range(20):
                p0, p1 = 2 * math.pi * k / 20, 2 * math.pi * (k + 1) / 20
                pts = [(*face, z), (*(face + u * r * math.cos(p0)), z + r * math.sin(p0)),
                       (*(face + u * r * math.cos(p1)), z + r * math.sin(p1)), (*face, z)]
                quad_facing(mesh, pts, (*(v * s), 0), M["bronze"])
        block(c, wide + 0.55, deep + 0.55, g0 + top - 0.75, g0 + top - 0.3, "stone")
        block(c, wide + 0.1, deep + 0.1, g0 + top - 0.3, g0 + top, "dome")

    ia, ib = a + u * wide / 2, b - u * wide / 2         # the truss between the towers' inner faces
    bow = lambda t: 4 * t * (1 - t)
    low = lambda t: g0 + 4.0 + 1.3 * bow(t)
    high = lambda t: g0 + 5.3 + 1.45 * bow(t)
    n = 16
    for s in (-0.3, 0.3):
        at = lambda t, z: (*(ia + (ib - ia) * t + v * s), z)
        for k in range(n):
            t0, t1 = k / n, (k + 1) / n
            add_box(mesh, at(t0, low(t0)), at(t1, low(t1)), 0.16, 0.2, M["green"])
            add_box(mesh, at(t0, high(t0)), at(t1, high(t1)), 0.16, 0.2, M["green"])
            add_box(mesh, at(t0, low(t0) if k % 2 else high(t0)), at(t1, high(t1) if k % 2 else low(t1)), 0.09, 0.11, M["green"])
        for k in range(n + 1):
            x, y, z = at(k / n, low(k / n))
            add_post(mesh, x, y, z, high(k / n) + 0.1, 0.06, M["green"], 6)
    for k in range(0, n + 1, 4):                        # ties between the two faces
        m = ia + (ib - ia) * k / n
        add_box(mesh, (*(m - v * 0.3), high(k / n)), (*(m + v * 0.3), high(k / n)), 0.1, 0.12, M["green"])

    # --- the ground round it, over the aerial photo (which shows the arch flattened onto the road) ---
    road = shapely.Polygon(spec["road"])
    beds = [shapely.Polygon(p) for p in spec["beds"]]
    walks = unary_union([shapely.LineString(p).buffer(1.25, quad_segs=3) for p in spec["walks"]]).difference(road)
    median = shapely.LineString(spec["median"])
    nose = shapely.ops.substring(median, median.length - 2.6, median.length)
    add_draped(mesh, road, ground, 0.36, M["gateroad"])
    add_draped(mesh, walks, ground, 0.50, M["gatewalk"])
    add_draped(mesh, unary_union(beds).difference(walks).difference(road), ground, 0.52, M["mulch"])
    add_draped(mesh, median.buffer(0.85, quad_segs=4).difference(nose.buffer(0.86)), ground, 0.62, M["gatewalk"])
    add_draped(mesh, nose.buffer(0.85, quad_segs=4), ground, 0.62, M["gold"])

    rng = np.random.default_rng(5)
    for pts, bed in zip(spec["walls"], beds):
        arc = gate_arc(pts)
        base = min(float(ground.at([p[0]], [p[1]])[0]) for p in arc)
        for p0, p1 in zip(arc[:-1], arc[1:]):
            add_box(mesh, (*p0, base - 0.2), (*p1, base - 0.2), 0.55, 1.9, M["stone"])
            add_box(mesh, (*p0, base + 1.7), (*p1, base + 1.7), 0.75, 0.16, M["dome"])
        curve = shapely.LineString(arc)
        x0, y0, x1, y1 = bed.bounds
        placed = []
        for _ in range(900):
            x, y, r = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0.25, 0.42)
            pt = Point(x, y)
            if (not bed.buffer(-0.4).contains(pt) or curve.distance(pt) < 0.7 + r or walks.distance(pt) < r
                    or any(math.hypot(x - q, y - w) < r + s for q, w, s in placed)):
                continue
            placed.append((x, y, r))
            add_shrub(mesh, x, y, float(ground.at([x], [y])[0]) + 0.4, r)


def edge_out(ring, i):
    """Edge i of a counter-clockwise ring: its ends and the unit normal pointing outward."""
    a, b = np.array(ring[i], float), np.array(ring[(i + 1) % len(ring)], float)
    d = (b - a) / np.linalg.norm(b - a)
    return a, b, np.array([d[1], -d[0]])


def face_panel(mesh, a, b, out, z0, z1, mat, proud=0.1):
    """A flat slab on the wall from a to b."""
    add_box(mesh, (*(a + out * proud / 2), z0), (*(b + out * proud / 2), z0), proud, z1 - z0, M[mat])


def add_exum(mesh, spec, ground, bid):
    """The Exum Center as on the official map: clean flat-roofed blocks at their lidar heights, pale walls,
    a brick base on the entrance side, tall windows on the west wing, the entrance portico and canopy."""
    meta = json.loads((DATA / "lidar" / "full_dsm.json").read_text())
    dsm = np.load(DATA / "lidar" / "full_dsm.npy")

    def roof_z(poly):                                   # median lidar height inside the block
        x0, y0, x1, y1 = poly.bounds
        X, Y = np.meshgrid(np.arange(int(x0), int(x1) + 1) + 0.5, np.arange(int(y0), int(y1) + 1) + 0.5)
        keep = shapely.contains_xy(poly.buffer(-1.0), X, Y)
        col, row = (X[keep] - meta["x_min"]).astype(int), (meta["y_max"] - Y[keep]).astype(int)
        return float(np.nanmedian(dsm[row, col]))          # elevation, as the meshes use

    def base_z(ring):
        return float(np.min(ground.at([p[0] for p in ring], [p[1] for p in ring]))) - 0.3

    def block(pts, wall="gymwall", top=None, brick=0.0):
        poly = orient(Polygon(pts), 1.0)
        ring = list(poly.exterior.coords)[:-1]
        top = roof_z(poly) if top is None else top
        add_block(mesh, poly, base_z(ring), top, bid, wall=wall, roof_mat="gymroof")
        for i in range(len(ring)):
            a, b, out = edge_out(ring, i)
            face_panel(mesh, a, b, out, top - 0.35, top + 0.25, "gymtrim", 0.14)
            if brick and float(out @ (0.62, -0.78)) > 0.55 and np.linalg.norm(b - a) > 2:     # south-east faces
                g = float(np.min(ground.at([a[0], b[0]], [a[1], b[1]])))
                face_panel(mesh, a, b, out, g - 0.3, min(g + brick, top - 0.4), "gymbrick", 0.16)
        return top

    tops = [block(p, brick=4.2) for p in spec["blocks"]]
    for p in spec["annexes"]:
        ring = list(orient(Polygon(p), 1.0).exterior.coords)[:-1]
        block(p, wall="gymbrick", top=float(np.mean(ground.at([q[0] for q in ring], [q[1] for q in ring]))) + 5.2)

    # tall windows and the white double door on the west wing's south-west face
    w = spec["windows"]
    a, b = (np.array(p, float) for p in w["edge"])
    d = (b - a) / np.linalg.norm(b - a)
    out = np.array([d[1], -d[0]])
    if out @ (-0.78, -0.62) < 0:
        out = -out
    g = float(np.min(ground.at([a[0], b[0]], [a[1], b[1]])))
    for t in w["at"]:
        m = a + (b - a) * t
        face_panel(mesh, m - d * 1.25, m + d * 1.25, out, g + 2.3, g + 8.2, "gymtrim", 0.14)
        face_panel(mesh, m - d * 0.95, m + d * 0.95, out, g + 2.55, g + 7.95, "win", 0.22)
    m = a + (b - a) * w["door_at"]
    face_panel(mesh, m - d * 2.2, m + d * 2.2, out, g, g + 3.6, "dome", 0.16)
    for k in (-1.1, 0.0, 1.1):
        face_panel(mesh, m + d * (k - 0.45), m + d * (k + 0.45), out, g + 0.1, g + 2.7, "win", 0.24)

    # entrance: a gable over the middle annex's south-east face, an arched glass door and columns
    ring = list(orient(Polygon(spec["portico"]), 1.0).exterior.coords)[:-1]
    i = max(range(len(ring)), key=lambda k: float(edge_out(ring, k)[2] @ (0.62, -0.78)))
    a, b, out = edge_out(ring, i)
    g = float(np.mean(ground.at([q[0] for q in ring], [q[1] for q in ring])))
    mid, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
    eave = g + 5.45
    for proud in (0.35, -0.1):
        o = out * proud
        l, r, t = (*(a + o), eave), (*(b + o), eave), (*(mid + o), eave + 2.3)
        quad_facing(mesh, [l, r, t, l], (*out, 0), M["gymbrick"])
    for p0, p1 in ((a, mid), (mid, b)):
        za, zb = (eave, eave + 2.3) if p1 is mid else (eave + 2.3, eave)
        add_box(mesh, (*(p0 + out * 0.15), za), (*(p1 + out * 0.15), zb), 0.8, 0.28, M["stone"])
    face_panel(mesh, a, b, out, eave - 0.3, eave + 0.05, "stone", 0.45)
    face_panel(mesh, mid - d * 1.7, mid + d * 1.7, out, g, g + 3.2, "win", 0.2)
    face = mid + out * 0.22
    for k in range(12):                                 # the arch over the door
        t0, t1 = math.pi * k / 12, math.pi * (k + 1) / 12
        p0 = (*(face + d * 1.7 * math.cos(t0)), g + 3.2 + 1.2 * math.sin(t0))
        p1 = (*(face + d * 1.7 * math.cos(t1)), g + 3.2 + 1.2 * math.sin(t1))
        quad_facing(mesh, [(*face, g + 3.2), p0, p1, (*face, g + 3.2)], (*out, 0), M["win"])
        add_box(mesh, p0, p1, 0.3, 0.25, M["stone"])
    for k in (-2.3, -0.6, 0.6, 2.3):
        x, y = mid + d * k + out * 0.7
        add_post(mesh, x, y, g - 0.2, g + 3.3 if abs(k) > 1 else g + 0.01, 0.2, M["stone"], 8)

    # the rounded canopy by the south doors
    c = orient(Polygon(spec["canopy"]), 1.0).buffer(1.2, quad_segs=6)
    ring = list(c.exterior.coords)[:-1]
    g = float(np.mean(ground.at([q[0] for q in ring], [q[1] for q in ring])))
    add_block(mesh, c, g + 3.4, g + 4.0, bid, wall="gymtrim", roof_mat="gymroof")
    for x, y in ring[::6]:
        add_post(mesh, x, y, g - 0.2, g + 3.4, 0.14, M["stone"], 8)


def add_booth(mesh, spec, ground, bid):
    """The guarded entrance booth on University Drive: a brick house under a flat overhanging roof, and a
    striped barrier arm over each lane."""
    poly = orient(Polygon(spec["roof"]), 1.0).minimum_rotated_rectangle
    poly = orient(poly, 1.0)
    ring = list(poly.exterior.coords)[:-1]
    g = float(np.mean(ground.at([q[0] for q in ring], [q[1] for q in ring])))
    c = np.array(poly.centroid.coords[0])
    a, b = np.array(ring[0]), np.array(ring[1])
    e = np.array(ring[2]) - b
    u, v = (b - a, e) if np.linalg.norm(b - a) >= np.linalg.norm(e) else (e, b - a)
    L, W = np.linalg.norm(u), np.linalg.norm(v)
    u, v = u / L, v / W                                 # u along the booth, v across it

    def box(off_u, off_v, lu, lv, z0, z1, mat):
        m = c + u * off_u + v * off_v
        add_box(mesh, (*(m - u * lu / 2), z0), (*(m + u * lu / 2), z0), lv, z1 - z0, M[mat])

    box(0, 0, L * 0.6, W * 0.7, g - 0.3, g + 1.0, "gymbrick")
    box(0, 0, L * 0.6 - 0.2, W * 0.7 - 0.2, g + 1.0, g + 2.5, "win")
    for su in (-1, 1):
        for sv in (-1, 1):
            box(su * L * 0.3, sv * W * 0.35, 0.45, 0.45, g - 0.3, g + 3.4, "gymbrick")
            box(su * (L / 2 - 0.4), sv * (W / 2 - 0.4), 0.55, 0.55, g - 0.3, g + 3.4, "gymbrick")
    box(0, 0, L * 0.62, W * 0.72, g + 2.5, g + 3.4, "gymbrick")
    box(0, 0, L, W, g + 3.4, g + 3.95, "dome")
    box(0, 0, L - 0.7, W - 0.7, g + 3.95, g + 4.25, "gymroof")
    for sv in (-1, 1):                                  # barrier arms, out over the two lanes
        foot = c + v * sv * (W / 2 + 0.4) + u * L * 0.25
        add_post(mesh, *foot, g - 0.2, g + 1.1, 0.18, M["gymtrim"], 8)
        for k in range(8):
            p0, p1 = foot + v * sv * 0.55 * k, foot + v * sv * 0.55 * (k + 1)
            add_box(mesh, (*p0, g + 1.0), (*p1, g + 1.0), 0.1, 0.12, M["flagred" if k % 2 else "dome"])


def add_horse(mesh, at, ground_z, face, raised):
    """One of the four gilded horses, standing, head up, `face` = unit vector it looks along."""
    side = np.array([-face[1], face[0]])
    K = 1.4                                              # a little over life size
    p = lambda f, s, z: (*(at + (face * f + side * s) * K), ground_z + z * K)
    beam = lambda m, p0, p1, w, t, mat: add_box(m, p0, p1, w * K, t * K, mat)
    beam(mesh, p(-0.75, 0, 1.0), p(0.6, 0, 1.0), 0.66, 0.66, M["horse"])            # body
    beam(mesh, p(0.45, 0, 1.35), p(0.95, 0, 2.05), 0.36, 0.55, M["horse"])           # neck
    beam(mesh, p(0.85, 0, 2.25), p(1.35, 0, 2.05), 0.24, 0.28, M["horse"])          # head
    for s in (-0.08, 0.08):
        beam(mesh, p(0.9, s, 2.5), p(0.98, s, 2.5), 0.07, 0.18, M["horse"])         # ears
    beam(mesh, p(-0.75, 0, 1.45), p(-1.2, 0, 0.8), 0.14, 0.16, M["horse"])          # tail
    for s in (-0.18, 0.18):
        beam(mesh, p(-0.65, s, 0), p(-0.6, s, 0), 0.17, 1.05, M["horse"])           # hind legs
        if (s > 0) == raised:                                                          # one foreleg lifted
            beam(mesh, p(0.45, s, 0.75), p(0.9, s, 0.95), 0.15, 0.2, M["horse"])
            beam(mesh, p(0.82, s, 0.4), p(0.92, s, 0.4), 0.14, 0.6, M["horse"])
        else:
            beam(mesh, p(0.4, s, 0), p(0.5, s, 0), 0.15, 1.05, M["horse"])


def add_quattro(mesh, spec, ground):
    """The Quattro Cavalli: four horses in a row on a stone plinth facing the Capitol, the paved court,
    three flags and the planting round it."""
    plaza = Polygon(spec["plaza"])
    add_draped(mesh, plaza, ground, 0.5, M["gatewalk"])
    a, b = (np.array(p, float) for p in spec["horses"])
    g = float(np.mean(ground.at([a[0], b[0]], [a[1], b[1]]))) + 0.45
    d = (b - a) / np.linalg.norm(b - a)
    add_box(mesh, (*(a - d * 1.0), g - 0.5), (*(b + d * 1.0), g - 0.5), 3.1, 1.3, M["stone"])
    add_box(mesh, (*(a - d * 1.15), g + 0.8), (*(b + d * 1.15), g + 0.8), 3.4, 0.2, M["dome"])
    r = math.radians(spec["face_deg"])
    face = np.array([math.sin(r), math.cos(r)])
    for i in range(4):
        add_horse(mesh, a + (b - a) * (i + 0.02) / 3.04, g + 1.0, face, i % 2 == 0)
    fly = np.array([0.94, -0.34])                       # the way the flags hang
    for i, (x, y) in enumerate(spec["flags"]):
        z = float(ground.at([x], [y])[0])
        add_post(mesh, x, y, z, z + 11.0, 0.11, M["curb"], 8)
        add_post(mesh, x, y, z + 11.0, z + 11.25, 0.2, M["gold"], 8)
        p = np.array((x, y)) + fly * 0.12
        if i == 0:                                      # United States: stripes and the blue canton
            for k in range(7):
                add_box(mesh, (*p, z + 9.1 + k * 0.24), (*(p + fly * 2.6), z + 9.1 + k * 0.24), 0.06, 0.24,
                        M["dome" if k % 2 else "flagred"])
            add_box(mesh, (*p, z + 9.82), (*(p + fly * 1.1), z + 9.82), 0.09, 0.96, M["flagblue"])
        else:                                           # Kentucky (blue) and the university (green), plain
            add_box(mesh, (*p, z + 9.1), (*(p + fly * 2.6), z + 9.1), 0.06, 1.68, M["flagblue" if i == 1 else "flaggreen"])
    rng = np.random.default_rng(11)
    for arc in spec["shrubs"]:
        line = LineString(arc)
        bed = line.buffer(1.5, cap_style="round").difference(plaza)
        add_draped(mesh, bed, ground, 0.47, M["mulch"])
        for x, y in along(line, 0.95):
            x, y = x + rng.uniform(-0.15, 0.15), y + rng.uniform(-0.15, 0.15)
            add_shrub(mesh, x, y, float(ground.at([x], [y])[0]) + 0.4, rng.uniform(0.35, 0.55))


def lidar_z(pts):
    """Median lidar height inside an outline (elevation, as the meshes use)."""
    poly = Polygon(pts)
    meta = json.loads((DATA / "lidar" / "full_dsm.json").read_text())
    dsm = np.load(DATA / "lidar" / "full_dsm.npy")
    x0, y0, x1, y1 = poly.bounds
    X, Y = np.meshgrid(np.arange(int(x0), int(x1) + 1) + 0.5, np.arange(int(y0), int(y1) + 1) + 0.5)
    keep = shapely.contains_xy(poly.buffer(-1.0), X, Y)
    col, row = (X[keep] - meta["x_min"]).astype(int), (meta["y_max"] - Y[keep]).astype(int)
    return float(np.nanmedian(dsm[row, col]))


def ground_range(ground, pts):
    z = ground.at([p[0] for p in pts], [p[1] for p in pts])
    return float(np.min(z)), float(np.mean(z))


def plain_block(mesh, pts, ground, bid, top, wall="gymbrick", roof="gymroof", coping="gymtrim"):
    """A clean flat-roofed block with a coping round its edge. Returns its counter-clockwise ring."""
    poly = orient(Polygon(pts), 1.0)
    ring = list(poly.exterior.coords)[:-1]
    add_block(mesh, poly, ground_range(ground, ring)[0] - 0.3, top, bid, wall=wall, roof_mat=roof)
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        face_panel(mesh, a, b, out, top - 0.25, top + 0.2, coping, 0.14)
    return ring


def windows_along(mesh, a, b, out, ground_z, rows, step=4.5, w=1.2, h=1.5):
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    n = int((L - 2) // step)
    for k in range(n):
        m = a + d * (L / 2 + (k - (n - 1) / 2) * step)
        for z in rows:
            face_panel(mesh, m - d * (w / 2 + 0.12), m + d * (w / 2 + 0.12), out, ground_z + z - 0.12, ground_z + z + h + 0.12, "stone", 0.1)
            face_panel(mesh, m - d * w / 2, m + d * w / 2, out, ground_z + z, ground_z + z + h, "win", 0.16)


def add_utility(mesh, spec, ground, bid):
    """James A. Jordan Utility Building: the long brick hall with its roof in three sections, and the
    cooling unit with three fans at its north end."""
    top = lidar_z(spec["main"])
    ring = plain_block(mesh, spec["main"], ground, bid, top)
    g = ground_range(ground, ring)[1]
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        if np.linalg.norm(b - a) > 30:
            windows_along(mesh, a, b, out, g, (1.4,), step=6.0)
        elif out[1] < -0.7:                                  # south end: doors and a window
            d = (b - a) / np.linalg.norm(b - a)
            m = (a + b) / 2
            face_panel(mesh, m - d * 4.2, m - d * 1.8, out, g, g + 3.0, "win", 0.18)
            windows_along(mesh, m + d * 0.5, b, out, g, (1.4,), step=2.5)
    for a, b in spec["seams"]:                               # the parapets between the roof sections
        add_box(mesh, (*a, top), (*b, top), 0.4, 0.45, M["gymtrim"])
    utop = max(lidar_z(spec["unit"]), top + 0.6)
    plain_block(mesh, spec["unit"], ground, bid, utop, wall="gymtrim", roof="darkroof", coping="dome")
    u = np.array(spec["unit"], float)
    north, south = (u[0] + u[1]) / 2, (u[2] + u[3]) / 2
    ends = [u[0] + (u[0] - u[1]) * 0.06, u[1] + (u[1] - u[0]) * 0.06]
    for a_, b_ in ((ends[0], ends[1]),):
        add_box(mesh, (*a_, utop + 0.9), (*b_, utop + 0.9), 0.18, 0.18, M["green"])
        for x, y in along(LineString([a_, b_]), 1.6):
            add_post(mesh, x, y, utop, utop + 0.95, 0.07, M["green"], 6)
    for t in (0.2, 0.5, 0.8):                                # three round fans
        x, y = north + (south - north) * t
        add_post(mesh, x, y, utop, utop + 0.55, 1.55, M["dome"], 16)
        add_post(mesh, x, y, utop, utop + 0.6, 1.2, M["darkroof"], 16)
        for k in range(12):
            a0, a1 = 2 * math.pi * k / 12, 2 * math.pi * (k + 1) / 12
            pts = [(x, y, utop + 0.6), (x + 1.2 * math.cos(a0), y + 1.2 * math.sin(a0), utop + 0.6),
                   (x + 1.2 * math.cos(a1), y + 1.2 * math.sin(a1), utop + 0.6), (x, y, utop + 0.6)]
            quad_facing(mesh, pts, (0, 0, 1), M["darkroof"])


def add_warehouse(mesh, spec, ground, bid):
    """R. H. Jordan Warehouse: two brick blocks joined by a low link, four garage doors on the south face
    and a lean-to beside them."""
    for pts in spec["blocks"]:
        plain_block(mesh, pts, ground, bid, lidar_z(pts))
    g = ground_range(ground, spec["link"])[1]
    plain_block(mesh, spec["link"], ground, bid, g + 3.2)
    plain_block(mesh, spec["leanto"], ground, bid, ground_range(ground, spec["leanto"])[1] + 3.0, roof="gymbrick")
    a, b = (np.array(p, float) for p in spec["doors_edge"])
    d = (b - a) / np.linalg.norm(b - a)
    out = np.array([d[1], -d[0]])
    if out[1] > 0:
        out = -out
    L = np.linalg.norm(b - a)
    g = ground_range(ground, [a, b])[1]
    for k in range(4):
        m = a + d * L * (k + 0.5) / 4
        face_panel(mesh, m - d * 1.75, m + d * 1.75, out, g - 0.1, g + 3.7, "stone", 0.14)
        face_panel(mesh, m - d * 1.55, m + d * 1.55, out, g - 0.1, g + 3.45, "dome", 0.22)
        for z in (0.9, 1.75, 2.6):
            face_panel(mesh, m - d * 1.55, m + d * 1.55, out, g + z, g + z + 0.06, "gymtrim", 0.26)


def add_coop(mesh, spec, ground, bid):
    """Cooperative Extension Building: two brick storeys with rows of windows under a dark hipped roof
    with a flat top, and the white gabled entrance with its steps."""
    poly = orient(Polygon(spec["outline"]), 1.0)
    ring = list(poly.exterior.coords)[:-1]
    eave = lidar_z(spec["outline"]) - 1.2
    low, g = ground_range(ground, ring)
    add_block(mesh, poly, low - 0.3, eave, bid, wall="gymbrick", flat=False)
    add_windows(mesh, poly, eave, {"height": eave - g, "building": "college"}, ground, bid,
                coping=False, spec={"windows": "punched"})
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        face_panel(mesh, a, b, out, eave - 0.35, eave + 0.05, "stone", 0.3)
    outer = poly.buffer(0.45, join_style="mitre")
    inner = poly.buffer(-2.4, join_style="mitre")
    rise = 2.1
    for part in polys(outer.difference(inner)):              # the sloping skirt of the roof
        for tri in triangles(part):
            z = [eave if outer.exterior.distance(Point(p)) < 0.05 else eave + rise for p in tri]
            mesh.tri(*[mesh.vert(x, y, h) for (x, y), h in zip(tri, z)], M["slate"], bid)
    for part in polys(inner):
        for tri in triangles(part):
            mesh.tri(*[mesh.vert(x, y, eave + rise) for x, y in tri], M["darkroof"], bid)

    # the entrance: a white gabled porch on the south-east face
    p = [np.array(q, float) for q in spec["porch"]]          # back-left, back-right, front-right, front-left
    back, front = (p[0] + p[1]) / 2, (p[3] + p[2]) / 2
    axis = (front - back) / np.linalg.norm(front - back)
    side = np.array([-axis[1], axis[0]])
    half = float(np.linalg.norm(p[1] - p[0])) / 2
    wall_top, ridge = eave - 0.2, eave + 1.7
    add_block(mesh, orient(Polygon(p), 1.0), g - 0.3, wall_top, bid, wall="dome", flat=False)
    for s in (-1, 1):
        a, b = back + side * s * (half + 0.3), front + side * s * (half + 0.3)
        quad_facing(mesh, [(*a, wall_top), (*b, wall_top), (*(front + axis * 0.0), ridge), (*back, ridge)],
                    (*(side * s), 1.0), M["dome"])
    for end, sign in ((front, 1), (back, -1)):
        l, r = end - side * half, end + side * half
        quad_facing(mesh, [(*l, wall_top), (*r, wall_top), (*end, ridge), (*l, wall_top)], (*(axis * sign), 0), M["dome"])
    face_panel(mesh, front - side * 1.5, front + side * 1.5, axis, g + 0.6, g + 5.4, "win", 0.14)
    for k in (-1.55, -0.5, 0.5, 1.55):
        face_panel(mesh, front + side * (k - 0.07), front + side * (k + 0.07), axis, g + 0.6, g + 5.4, "dome", 0.24)
    for k in range(6):                                       # steps down to the drive
        c = front + axis * (0.6 + 0.6 * k)
        top = g + 0.6 - 0.1 * k
        add_box(mesh, (*(c - side * 2.2), g - 0.3), (*(c + side * 2.2), g - 0.3), 0.6, top - g + 0.3, M["gatewalk"])
    for s in (-1, 1):
        a, b = front + side * s * 2.15 + axis * 0.3, front + side * s * 2.15 + axis * 3.9
        add_box(mesh, (*a, g + 1.55), (*b, g + 1.05), 0.1, 0.1, M["flagblue"])
        for t in (0.0, 0.5, 1.0):
            x, y = a + (b - a) * t
            add_post(mesh, x, y, g - 0.2, g + 1.55 - 0.5 * t, 0.06, M["flagblue"], 6)


def add_khall(mesh, spec, ground, bid):
    """Kentucky Hall: three brick wings round a court under one hipped roof with gabled and green
    barrel-roofed dormers, the flat-roofed wing on the north-east, and the court's entrance block, tower
    and canopies."""
    O = [np.array(q, float) for q in spec["outer"]]
    I = [np.array(q, float) for q in spec["inner"]]
    eave, ridge = spec["eave"], spec["ridge"]
    poly = orient(Polygon([*O, *I[::-1]]), 1.0)
    ring = list(poly.exterior.coords)[:-1]
    add_block(mesh, poly, ground_range(ground, ring)[0] - 0.3, eave, bid, wall="gymbrick", flat=False)
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        g = ground_range(ground, [a, b, (a + b) / 2])[1]
        face_panel(mesh, a, b, out, eave - 0.35, eave + 0.02, "stone", 0.3)
        rows = [z for z in (1.0, 3.9, 6.8) if g + z + 1.6 < eave - 0.45]
        windows_along(mesh, a, b, out, g, rows, step=3.3, w=1.0, h=1.55)

    mid = [(o + i) / 2 for o, i in zip(O, I)]                  # ridge: down the middle of each wing
    half = float(np.mean([np.linalg.norm(o - i) for o, i in (((O[0]), I[0]), ((O[3]), I[3]))])) / 2
    R = [mid[0] + (mid[1] - mid[0]) / np.linalg.norm(mid[1] - mid[0]) * half, mid[1], mid[2],
         mid[3] + (mid[2] - mid[3]) / np.linalg.norm(mid[2] - mid[3]) * half]
    edge = list(poly.buffer(0.45, join_style="mitre").exterior.coords)[:-1]
    near = lambda q: np.array(min(edge, key=lambda e: math.hypot(e[0] - q[0], e[1] - q[1])))
    Oe, Ie = [near(q) for q in O], [near(q) for q in I]
    up = (0, 0, 1)
    for k in range(3):
        for line in (Oe, Ie):
            quad_facing(mesh, [(*line[k], eave), (*line[k + 1], eave), (*R[k + 1], ridge), (*R[k], ridge)], up, M["darkroof"])
    for k in (0, 3):                                           # hipped wing ends
        quad_facing(mesh, [(*Oe[k], eave), (*Ie[k], eave), (*R[k], ridge), (*Oe[k], eave)], up, M["darkroof"])

    def dormer(x, y, wing, arched):
        a, b = O[wing], O[wing + 1]
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([-d[1], d[0]])
        if np.dot(out, a - I[wing]) < 0:
            out = -out
        c = np.array([x, y])
        run = max(0.8, float(np.dot(a - c, out)))              # how far in from the eave line
        zr = eave + (ridge - eave) * min(run, half) / half
        w, hgt = (1.9, 1.2) if arched else (1.7, 1.25)
        front, back = c + out * 1.0, c - out * 1.6
        base = eave + (ridge - eave) * max(run - 1.0, 0.0) / half - 0.15
        top = base + hgt + 0.25
        wall = "gymtrim"
        add_box(mesh, (*back, base), (*front, base), w, top - base, M[wall])
        face_panel(mesh, front - d * 0.45, front + d * 0.45, out, base + 0.3, top - 0.12, "win", 0.1)
        lip = front + out * 0.2
        if arched:
            pts = [(math.cos(t) * (w / 2 + 0.1), math.sin(t) * 0.85) for t in np.linspace(math.pi, 0, 9)]
        else:
            pts = [(-(w / 2 + 0.15), 0.0), (0.0, 0.8), (w / 2 + 0.15, 0.0)]
        roof = "teal" if arched else "darkroof"
        for (s0, h0), (s1, h1) in zip(pts[:-1], pts[1:]):
            n = d * ((s0 + s1) / 2)
            quad_facing(mesh, [(*(back + d * s0), top + h0), (*(lip + d * s0), top + h0),
                               (*(lip + d * s1), top + h1), (*(back + d * s1), top + h1)], (*n, 1.0), M[roof])
            quad_facing(mesh, [(*(front + d * s0), top + h0), (*(front + d * s1), top + h1),
                               (*front, top), (*(front + d * s0), top + h0)], (*out, 0.0), M["stone"])

    for x, y, wing in spec["gables"]:
        dormer(x, y, wing, False)
    for x, y, wing in spec["arches"]:
        dormer(x, y, wing, True)

    def pyramid(pts, z, rise, over=0.25):
        sq = list(orient(Polygon(pts).buffer(over, join_style="mitre"), 1.0).exterior.coords)[:-1]
        cx, cy = np.mean([q[0] for q in sq]), np.mean([q[1] for q in sq])
        for k in range(len(sq)):
            a, b = sq[k], sq[(k + 1) % len(sq)]
            quad_facing(mesh, [(*a, z), (*b, z), (cx, cy, z + rise), (*a, z)], up, M["teal"])

    an = plain_block(mesh, spec["annex"], ground, bid, lidar_z(spec["annex"]))
    g = ground_range(ground, an)[1]
    for i in range(len(an)):
        a, b, out = edge_out(an, i)
        if np.linalg.norm(b - a) > 8:
            windows_along(mesh, a, b, out, g, (1.0, 3.9), step=2.8, w=1.0, h=1.5)

    gc = ground_range(ground, spec["entry"])[1]                 # the court
    en = plain_block(mesh, spec["entry"], ground, bid, gc + 7.2)
    for i in range(len(en)):
        a, b, out = edge_out(en, i)
        if np.linalg.norm(b - a) > 8:
            windows_along(mesh, a, b, out, gc, (0.5, 3.6), step=1.7, w=1.2, h=2.6)
    tw = plain_block(mesh, spec["tower"], ground, bid, gc + 9.0)
    for i in range(len(tw)):
        a, b, out = edge_out(tw, i)
        m, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        face_panel(mesh, m - d * 0.75, m + d * 0.75, out, gc + 0.3, gc + 8.3, "win", 0.14)
        for z in (2.6, 4.6, 6.6):
            face_panel(mesh, m - d * 0.8, m + d * 0.8, out, gc + z, gc + z + 0.14, "stone", 0.2)
    pyramid(spec["tower"], gc + 9.2, 2.6, 0.45)

    gz_pts = spec["gazebo"]
    low, g = ground_range(ground, gz_pts)
    for x, y in gz_pts:
        add_post(mesh, x, y, low - 0.2, g + 3.0, 0.14, M["stone"], 8)
    for k in range(4):
        add_box(mesh, (*gz_pts[k], g + 2.85), (*gz_pts[(k + 1) % 4], g + 2.85), 0.2, 0.3, M["stone"])
    pyramid(gz_pts, g + 3.15, 1.5, 0.4)

    # the stair bay and door on the north-west wing's court face, and the door on the south-east front
    for a, b, inward, t, bay in ((I[0], I[1], O[0] - I[0], 0.3, True), (O[2], O[3], I[2] - O[2], 0.14, False)):
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([-d[1], d[0]])
        if np.dot(out, inward) > 0:
            out = -out
        c = a + (b - a) * t
        g = ground_range(ground, [c + out])[1]
        if bay:
            plain_block(mesh, [c - d * 4.4, c - d * 1.4, c - d * 1.4 + out * 1.6, c - d * 4.4 + out * 1.6],
                        ground, bid, g + 6.6)
        face_panel(mesh, c - d * 0.9, c + d * 0.9, out, g, g + 2.6, "win", 0.2)
        pyramid([c - d * 1.3, c + d * 1.3, c + d * 1.3 + out * 1.4, c - d * 1.3 + out * 1.4], g + 2.9, 0.8, 0.1)
        for k in range(4):
            q = c + out * (0.4 + 0.45 * k)
            add_box(mesh, (*(q - d * 1.2), g - 0.4), (*(q + d * 1.2), g - 0.4), 0.45, 0.95 - 0.14 * k, M["gatewalk"])


def add_gabled(mesh, pts, ground, bid, eave, ridge, wall="gymbrick", roof="brownroof", over=0.4):
    """A brick block under a gable roof. pts: four corners; edges 0-1 and 2-3 are the gable ends."""
    A, B, C, D = (np.array(q, float) for q in pts)
    poly = orient(Polygon([A, B, C, D]), 1.0)
    ring = list(poly.exterior.coords)[:-1]
    add_block(mesh, poly, ground_range(ground, ring)[0] - 0.3, eave, bid, wall=wall, flat=False)
    r0, r1 = (A + B) / 2, (C + D) / 2
    axis = (r1 - r0) / np.linalg.norm(r1 - r0)
    centre = (r0 + r1) / 2
    for p, q, end in ((A, B, r0), (D, C, r1)):
        out = axis if end is r1 else -axis
        quad_facing(mesh, [(*p, eave), (*q, eave), (*end, ridge), (*p, eave)], (*out, 0.0), M[wall])
    for p, q in ((A, D), (B, C)):
        side = (p + q) / 2 - centre
        side -= axis * np.dot(side, axis)
        side /= np.linalg.norm(side)
        drop = (ridge - eave) / max(1.0, float(np.dot((p + q) / 2 - centre, side)))
        pe, qe = p + side * over - axis * over, q + side * over + axis * over
        quad_facing(mesh, [(*pe, eave - over * drop), (*qe, eave - over * drop),
                           (*(r1 + axis * over), ridge), (*(r0 - axis * over), ridge)], (0, 0, 1), M[roof])


def add_atwood(mesh, spec, ground, bid):
    """Atwood Research Facility: the long brick hall under a brown gable roof with pointed dormers and tall
    arched windows, its flat-roofed north-west blocks and the lower gabled wings at the north-east end."""
    eave, ridge = spec["eave"], spec["ridge"]
    add_gabled(mesh, spec["main"], ground, bid, eave, ridge)
    A, B, C, D = (np.array(q, float) for q in spec["main"])
    centre = (A + B + C + D) / 4

    def outward(a, b):
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])
        return d, out if np.dot(out, (a + b) / 2 - centre) > 0 else -out

    def arched(a, b, step, rows, w=1.1):
        d, out = outward(a, b)
        L = np.linalg.norm(b - a)
        n = int((L - 3) // step)
        for k in range(n):
            m = a + d * (L / 2 + (k - (n - 1) / 2) * step)
            g = ground_range(ground, [m + out])[1]
            for z0, h in rows:
                if g + z0 + h + 0.6 > eave:
                    continue
                for frac, lo, hi in ((1.0, 0.0, h), (0.8, h, h + 0.25), (0.45, h + 0.25, h + 0.45)):
                    half = d * (w / 2) * frac
                    face_panel(mesh, m - half - d * 0.12, m + half + d * 0.12, out, g + z0 + lo - (0.12 if lo == 0 else 0),
                               g + z0 + hi + 0.12, "stone", 0.1)
                    face_panel(mesh, m - half, m + half, out, g + z0 + lo, g + z0 + hi, "win", 0.18)

    arched(A, B, 3.3, ((1.1, 1.6), (4.3, 2.0)))                        # south-west gable end
    arched(B, C, 3.6, ((0.9, 4.4),), w=1.3)                            # tall windows on the south-east face
    d, out = outward(B, C)
    m = B + (C - B) * 0.3
    g = ground_range(ground, [m + out])[1]
    face_panel(mesh, m - d * 0.9, m + d * 0.9, out, g, g + 2.6, "dome", 0.3)

    axis = ((C + D) / 2 - (A + B) / 2)
    axis /= np.linalg.norm(axis)
    half = float(np.linalg.norm(A - B)) / 2
    r0 = (A + B) / 2
    for q in spec["dormers"]:
        c = np.array(q, float)
        side = (c - r0) - axis * np.dot(c - r0, axis)
        dist = float(np.linalg.norm(side))
        side /= dist
        zf = ridge - (ridge - eave) * min(dist + 1.2, half) / half
        front = c + side * 1.2
        peak = min(zf + 2.1, ridge - 0.3)
        back = front - side * (half * (peak - zf) / (ridge - eave))
        l, r = front - axis * 1.9, front + axis * 1.9
        quad_facing(mesh, [(*l, zf), (*r, zf), (*front, peak), (*l, zf)], (*side, 0.0), M["gymbrick"])
        for s, e in ((-1, l), (1, r)):
            quad_facing(mesh, [(*(e + side * 0.25), zf), (*(front + side * 0.25), peak + 0.05), (*back, peak + 0.05),
                               (*(e + side * 0.25), zf)], (*(axis * s), 1.0), M["brownroof"])
        face_panel(mesh, front - axis * 0.35, front + axis * 0.35, side, zf + 0.3, zf + 1.15, "win", 0.1)
    for x, y in spec["vents"]:
        c = np.array([x, y])
        dist = float(np.linalg.norm((c - r0) - axis * np.dot(c - r0, axis)))
        z = ridge - (ridge - eave) * dist / half
        add_post(mesh, x, y, z - 0.2, z + 0.7, 0.3, M["dome"], 10)

    for pts, top in spec["flats"]:
        ring = plain_block(mesh, pts, ground, bid, top, roof="gymroof")
        for i in range(len(ring)):
            a, b, out = edge_out(ring, i)
            g = ground_range(ground, [(a + b) / 2 + out])[1]
            if np.linalg.norm(b - a) > 5 and not Polygon(spec["main"]).contains(Point(*((a + b) / 2 + out))):
                windows_along(mesh, a, b, out, g, [z for z in (1.0, 4.2) if g + z + 1.5 < top - 0.4], step=3.6)
    for pts, e, r in spec["cross"]:
        add_gabled(mesh, pts, ground, bid, e, r)
        q = [np.array(v, float) for v in pts]
        d = (q[2] - q[1]) / np.linalg.norm(q[2] - q[1])          # windows along the outer long face
        out = np.array([d[1], -d[0]])
        if np.dot(out, (q[1] + q[2]) / 2 - sum(q) / 4) < 0:
            out = -out
        g = ground_range(ground, [(q[1] + q[2]) / 2 + out])[1]
        windows_along(mesh, q[1], q[2], out, g, [z for z in (1.0, 3.9) if g + z + 1.4 < e - 0.2], step=3.4, w=1.0, h=1.4)
        for a, b in ((q[0], q[1]), (q[2], q[3])):
            m, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
            out = np.array([d[1], -d[0]])
            if np.dot(out, m - sum(q) / 4) < 0:
                out = -out
            g = ground_range(ground, [m + out])[1]
            face_panel(mesh, m - d * 0.55, m + d * 0.55, out, g + 1.0, min(g + 2.6, e - 0.3), "win", 0.16)
    pts, top = spec["green"]                                    # the green-roofed entrance
    ring = plain_block(mesh, pts, ground, bid, top, wall="gymbrick", roof="teal", coping="teal")
    pts, top = spec["bay"]                                      # the gabled bay on the south-east face
    add_gabled(mesh, pts, ground, bid, top, top + 1.2, over=0.25)


def window_columns(mesh, ground, a, b, out, levels, top, step, w, linked):
    """Columns of windows along a wall, one window a floor; `linked` runs one pale frame up each column."""
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    n = int((L - 1.6) // step)
    for k in range(n):
        m = a + d * (L / 2 + (k - (n - 1) / 2) * step)
        g = ground_range(ground, [m + out])[1]
        floors = [z for z in levels if z > g + 0.15 and z + 1.75 < top - 0.25]
        if not floors:
            continue
        half = d * (w / 2)
        if linked:                                       # one pale frame running up the column
            face_panel(mesh, m - half - d * 0.12, m + half + d * 0.12, out, floors[0] - 0.15, floors[-1] + 1.9, "stone", 0.1)
        for z in floors:
            if not linked:
                face_panel(mesh, m - half - d * 0.12, m + half + d * 0.12, out, z - 0.12, z + 1.87, "stone", 0.1)
            face_panel(mesh, m - half, m + half, out, z, z + 1.75, "win", 0.16)
            face_panel(mesh, m - d * 0.04, m + d * 0.04, out, z, z + 1.75, "stone", 0.2)


def add_hunter(mesh, spec, ground, bid):
    """Ann J. Hunter Hall: the long four-storey brick slab with its columns of windows under a flat roof, the
    stair bay with a tall window at the south-east end and the one-storey wing beyond it."""
    top, floor0 = spec["top"], spec["floor0"]
    ring = plain_block(mesh, spec["slab"], ground, bid, top)
    levels = [floor0 + 2.55 * i + 0.55 for i in range(4)]

    ends = []
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        L = np.linalg.norm(b - a)
        if L > 30:
            window_columns(mesh, ground, a, b, out, levels, top, 3.5, 1.7, out[0] < 0)   # continuous on the drive side
        elif L > 9:
            window_columns(mesh, ground, a, b, out, levels, top, 4.0, 1.0, False)
        elif out[1] < -0.3 and L > 2.5:
            ends.append((L, a, b, out))
    for _, a, b, out in sorted(ends, key=lambda e: -e[0])[:2]:  # the tall stair windows at the south end
        m, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        g = ground_range(ground, [m + out])[1]
        face_panel(mesh, m - d * 0.95, m + d * 0.95, out, g + 0.2, top - 0.9, "stone", 0.1)
        face_panel(mesh, m - d * 0.8, m + d * 0.8, out, g + 0.35, top - 1.05, "win", 0.18)
        for z in np.arange(g + 2.6, top - 2.0, 2.55):
            face_panel(mesh, m - d * 0.8, m + d * 0.8, out, z, z + 0.16, "stone", 0.24)

    for x, y in spec["units"]:
        add_box(mesh, (x - 0.5, y, top), (x + 0.5, y, top), 0.8, 0.55, M["gymtrim"])

    an = plain_block(mesh, spec["annex"], ground, bid, spec["annex_top"])
    slab = Polygon(spec["slab"])
    for i in range(len(an)):
        a, b, out = edge_out(an, i)
        if np.linalg.norm(b - a) > 4 and not slab.contains(Point(*((a + b) / 2 + out * 0.5))):
            g = ground_range(ground, [(a + b) / 2 + out])[1]
            if g + 2.3 < spec["annex_top"]:
                windows_along(mesh, a, b, out, g, (0.8,), step=2.6, w=1.3, h=1.4)
    add_wall(mesh, ground, [*spec["court"], spec["court"][0]], 1.0, thick=0.3, mat="gymtrim")
    pts = spec["canopy"]                                        # the white entrance canopy
    low, g = ground_range(ground, pts)
    for x, y in pts:
        add_post(mesh, x, y, low - 0.2, g + 2.7, 0.09, M["dome"], 8)
    add_block(mesh, orient(Polygon(pts), 1.0), g + 2.7, g + 2.95, bid, wall="dome", roof_mat="dome")


def add_battlements(mesh, a, b, out, top):
    """The castle parapet along one edge: a low brick wall with pale-capped merlons."""
    face_panel(mesh, a, b, out, top - 0.15, top + 0.05, "stone", 0.34)
    face_panel(mesh, a, b, out, top, top + 0.55, "gymbrick", 0.22)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    n = max(1, int(L // 1.15))
    for k in range(n):
        m = a + d * L * (k + 0.5) / n
        face_panel(mesh, m - d * 0.29, m + d * 0.29, out, top + 0.55, top + 1.05, "gymbrick", 0.24)
        face_panel(mesh, m - d * 0.33, m + d * 0.33, out, top + 1.05, top + 1.17, "stone", 0.3)


def add_jackson(mesh, spec, ground, bid):
    """Jackson Hall: three brick storeys with a castle parapet, round turrets at the corners and the square
    entrance tower."""
    top, ttop = spec["top"], spec["tower_top"]
    poly = orient(Polygon(spec["outline"]), 1.0)
    ring = list(poly.exterior.coords)[:-1]
    low = ground_range(ground, ring)[0]
    add_block(mesh, poly, low - 0.3, top, bid, wall="gymbrick", roof_mat="gymroof")
    tw = orient(Polygon(spec["tower"]), 1.0)
    tr = list(tw.exterior.coords)[:-1]
    add_block(mesh, tw, low - 0.3, ttop, bid, wall="gymbrick", roof_mat="gymroof")

    def windows(a, b, out, rows, step):
        g = ground_range(ground, [(a + b) / 2 + out])[1]
        face_panel(mesh, a, b, out, g - 0.2, g + 0.75, "stone", 0.14)            # pale base course
        windows_along(mesh, a, b, out, g, rows, step=step, w=1.0, h=1.75)

    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        add_battlements(mesh, a, b, out, top)
        if not tw.contains(Point(*((a + b) / 2 + out * 0.4))) and np.linalg.norm(b - a) > 3.6:
            windows(a, b, out, (1.3, 4.4, 7.4), 2.9)

    front = np.array(spec["tower"][:2], float)
    out_front = None
    for i in range(len(tr)):
        a, b, out = edge_out(tr, i)
        add_battlements(mesh, a, b, out, ttop)
        if not poly.contains(Point(*((a + b) / 2 + out * 0.4))):
            g = ground_range(ground, [(a + b) / 2 + out])[1]
            is_front = np.linalg.norm((a + b) / 2 - front.mean(axis=0)) < 0.5
            windows(a, b, out, (4.4, 7.4, 10.8) if is_front else (1.3, 4.4, 7.4, 10.8), 2.6)
            if is_front:
                out_front, door_a, door_b, door_g = out, a, b, g

    # the door in the tower, with its stone surround and the steps down from it
    m = (door_a + door_b) / 2
    d = (door_b - door_a) / np.linalg.norm(door_b - door_a)
    face_panel(mesh, m - d * 1.25, m + d * 1.25, out_front, door_g, door_g + 3.7, "stone", 0.2)
    face_panel(mesh, m - d * 0.9, m + d * 0.9, out_front, door_g + 0.95, door_g + 3.3, "win", 0.28)
    for k in range(6):
        q = m + out_front * (0.45 + 0.45 * k)
        add_box(mesh, (*(q - d * 1.5), door_g - 0.4), (*(q + d * 1.5), door_g - 0.4), 0.45, 1.35 - 0.16 * k, M["gatewalk"])
    for s in (-1.55, 1.55):
        add_rail(mesh, [m + d * s + out_front * 0.2, m + d * s + out_front * 2.9], [door_g + 0.95, door_g + 0.1], mat="dome")

    for i in spec["turrets"]:
        c = np.array(spec["outline"][i], float)
        g = ground_range(ground, [c])[0]
        r = 0.7 if i == 3 else 0.95
        head = top + (1.6 if i == 3 else 2.1)
        add_post(mesh, *c, g - 0.3, head, r, M["gymbrick"], 8)
        for z, extra, h in ((g - 0.2, 0.14, 1.0), (top - 0.2, 0.14, 0.25), (head - 0.55, 0.2, 0.25)):
            add_post(mesh, *c, z, z + h, r + extra, M["stone"], 8)
        for k in range(8):                                      # merlons round the turret head
            t = 2 * math.pi * (k + 0.5) / 8
            q = c + np.array([math.cos(t), math.sin(t)]) * (r - 0.02)
            add_post(mesh, *q, head, head + 0.45, 0.2, M["gymbrick"], 4)
            add_post(mesh, *q, head + 0.45, head + 0.55, 0.23, M["stone"], 4)


def add_blazer(mesh, spec, ground, bid):
    """Paul G. Blazer Library: the brick wings round a low triangular roof, its roof lantern and skylights,
    and the south front with its row of white bays and the arched entrance."""
    blocks = spec["blocks"]
    solids = {k: Polygon(v[0]).buffer(0) for k, v in blocks.items()}
    everything = shapely.union_all(list(solids.values())).buffer(0.3)
    a0, a1 = (np.array(q, float) for q in spec["front"])
    fd = (a1 - a0) / np.linalg.norm(a1 - a0)
    fout = np.array([fd[1], -fd[0]])
    if fout[1] > 0:
        fout = -fout
    for key, (pts, top) in blocks.items():
        ring = plain_block(mesh, pts, ground, bid, top, coping="stone")
        for i in range(len(ring)):
            a, b, out = edge_out(ring, i)
            L = np.linalg.norm(b - a)
            probe = Point(*((a + b) / 2 + out * 0.8))
            if L < 4.5:
                continue
            if not everything.contains(probe):
                if key == "south" and np.dot(out, fout) > 0.9:
                    continue
                g = ground_range(ground, [(a + b) / 2 + out])[1]
                rows = [z for z in (1.1, 4.5) if g + z + 1.5 < top - 0.6]
                if key == "nw" and out[0] > -0.3:
                    continue                                  # the north block is mostly blank brick
                windows_along(mesh, a, b, out, g, rows, step=3.1, w=1.1, h=1.5)
            elif solids["court"].contains(probe) and key == "east":    # windows looking over the low roof
                windows_along(mesh, a, b, out, blocks["court"][1], (0.9,), step=2.3, w=1.0, h=1.4)

    # the south front: white bays along the ground floor, the arched door and its round steps
    top = blocks["south"][1]
    L = np.linalg.norm(a1 - a0)
    door = a0 + (a1 - a0) * spec["door"]
    g = ground_range(ground, [a0 + fout, door + fout, a1 + fout])[1]
    for lo, hi in ((1.0, L * spec["door"] - 3.6), (L * spec["door"] + 3.6, L - 1.0)):
        n = max(1, int((hi - lo) // 2.2))
        face_panel(mesh, a0 + fd * lo, a0 + fd * hi, fout, g, g + 3.3, "dome", 0.16)
        for k in range(n):
            c = a0 + fd * (lo + (hi - lo) * (k + 0.5) / n)
            face_panel(mesh, c - fd * 0.65, c + fd * 0.65, fout, g + 0.55, g + 2.75, "win", 0.24)
            face_panel(mesh, c - fd * 0.65, c + fd * 0.65, fout, g + 2.05, g + 2.18, "dome", 0.3)
    for r, mat, proud in ((3.0, "stone", 0.2), (2.45, "win", 0.3)):
        face_panel(mesh, door - fd * r, door + fd * r, fout, g, g + 2.6, mat, proud)
        for k in range(10):                                   # the round arch, in slices
            z0, z1 = r * k / 10, r * (k + 1) / 10
            w = math.sqrt(max(r * r - ((z0 + z1) / 2) ** 2, 0.0))
            face_panel(mesh, door - fd * w, door + fd * w, fout, g + 2.6 + z0, g + 2.6 + z1, mat, proud)
    for x in (-0.82, 0.0, 0.82):
        face_panel(mesh, door + fd * (x - 0.05), door + fd * (x + 0.05), fout, g, g + 4.6, "stone", 0.38)
    heading = math.atan2(fout[1], fout[0])
    for k in range(4):
        r = 3.4 + 0.55 * k
        half = [door + r * np.array([math.cos(heading + t), math.sin(heading + t)]) for t in np.linspace(-1.45, 1.45, 15)]
        add_block(mesh, orient(Polygon(half), 1.0), g - 0.4, g + 0.55 - 0.14 * k, bid, wall="gatewalk", roof_mat="gatewalk")

    def pyramid(sq, z, rise, mat):
        sq = list(orient(Polygon(sq), 1.0).exterior.coords)[:-1]
        cx, cy = np.mean([q[0] for q in sq]), np.mean([q[1] for q in sq])
        for k in range(len(sq)):
            a, b = sq[k], sq[(k + 1) % len(sq)]
            quad_facing(mesh, [(*a, z), (*b, z), (cx, cy, z + rise), (*a, z)], (0, 0, 1), M[mat])

    for pts, base, mat in ((spec["lantern"], top, "darkroof"), (spec["court_light"], blocks["court"][1], "teal")):
        plain_block(mesh, pts, ground, bid, base + 1.1, wall="dome" if mat == "teal" else "gymtrim", roof="dome", coping="dome")
        pyramid(pts, base + 1.3, 1.4, mat)
    s = [np.array(q, float) for q in spec["skylight"]]          # the sloping glass roof light
    ht = blocks["east"][1]
    zs = [ht + 0.4, ht + 1.9, ht + 1.9, ht + 0.4]
    quad_facing(mesh, [(*q, z) for q, z in zip(s, zs)], (0, 0, 1), M["win"])
    for q, z in zip(s, zs):
        add_post(mesh, *q, ht - 0.1, z + 0.05, 0.14, M["dome"], 6)
    for t in (0.0, 0.33, 0.67, 1.0):
        p0, p1 = s[0] + (s[3] - s[0]) * t, s[1] + (s[2] - s[1]) * t
        add_box(mesh, (*p0, zs[0] + 0.02), (*p1, zs[1] + 0.02), 0.1, 0.1, M["dome"])

    c = np.array(spec["rotunda"], float)                        # the rounded glazed corner
    g = ground_range(ground, [c])[0]
    add_post(mesh, *c, g - 0.3, blocks["east"][1] + 0.3, 1.7, M["dome"], 16)
    for z in (1.0, 4.3):
        add_post(mesh, *c, g + z, g + z + 2.0, 1.76, M["win"], 16)


def add_combs(mesh, spec, ground, bid):
    """Bert T. Combs Hall: the four-storey brick block with columns of windows under a flat roof, its stair
    window at the south-west end and the one-storey entrance wing with its steps."""
    top, floor0 = spec["top"], spec["floor0"]
    ring = plain_block(mesh, spec["slab"], ground, bid, top)
    annex = Polygon(spec["annex"])
    levels = [floor0 + 2.65 * i + 0.55 for i in range(-1, 4)]      # a lower floor shows on the road side
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        L = np.linalg.norm(b - a)
        if L > 30:
            window_columns(mesh, ground, a, b, out, levels, top, 3.3, 1.5, True)
        elif L > 6:
            window_columns(mesh, ground, a, b, out, levels, top, 3.4, 1.0, False)
        elif out[1] < -0.3 and L > 3 and not annex.contains(Point(*((a + b) / 2 + out * 0.6))):
            m, d = (a + b) / 2, (b - a) / L                        # the tall stair window
            g = ground_range(ground, [m + out])[1]
            face_panel(mesh, m - d * 1.0, m + d * 1.0, out, g + 3.2, top - 0.7, "stone", 0.1)
            face_panel(mesh, m - d * 0.85, m + d * 0.85, out, g + 3.35, top - 0.85, "win", 0.18)
            for z in np.arange(g + 5.6, top - 1.6, 2.65):
                face_panel(mesh, m - d * 0.85, m + d * 0.85, out, z, z + 0.16, "stone", 0.24)
    for x, y in spec["units"]:
        add_box(mesh, (x - 0.45, y, top), (x + 0.45, y, top), 0.8, 0.6, M["gymtrim"])

    an = plain_block(mesh, spec["annex"], ground, bid, spec["annex_top"])
    slab = Polygon(spec["slab"])
    for i in range(len(an)):
        a, b, out = edge_out(an, i)
        L = np.linalg.norm(b - a)
        if L < 4 or slab.contains(Point(*((a + b) / 2 + out * 0.5))):
            continue
        m, d = (a + b) / 2, (b - a) / L
        g = ground_range(ground, [m + out])[1]
        if out[0] > 0.3:                                           # the glazed entrance facing the courtyard
            face_panel(mesh, m - d * 1.9, m + d * 1.9, out, g, g + 3.0, "stone", 0.14)
            for k in (-1.2, 0.0, 1.2):
                face_panel(mesh, m + d * (k - 0.5), m + d * (k + 0.5), out, g + 0.1, g + 2.75, "win", 0.22)
        else:
            windows_along(mesh, a, b, out, g, (0.9,), step=2.6, w=1.1, h=1.5)
    for line in spec["rails"]:                                      # the steps' handrails
        add_rail(mesh, line, [ground_range(ground, [q])[1] for q in line], mat="dome")


def add_mccullin(mesh, spec, ground, bid):
    """James L. McCullin Hall: the long four-storey brick hall under a dark gable roof, rows of windows and
    the gabled entrance bay on the courtyard side."""
    eave, ridge = spec["eave"], spec["ridge"]
    add_gabled(mesh, spec["outline"], ground, bid, eave, ridge, roof="darkroof")
    A, B, C, D = (np.array(q, float) for q in spec["outline"])
    centre = (A + B + C + D) / 4
    levels = [spec["floor0"] + 2.85 * i + 0.7 for i in range(4)]
    d = (D - A) / np.linalg.norm(D - A)
    out = np.array([d[1], -d[0]])
    if np.dot(out, (A + D) / 2 - centre) < 0:
        out = -out
    m = A + (D - A) * spec["door"]
    for a, b in ((A, B), (B, C), (C, D), (D, A)):
        n = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
        if np.dot(n, (a + b) / 2 - centre) < 0:
            n = -n
        face_panel(mesh, a, b, n, eave - 0.3, eave + 0.02, "stone", 0.3)
        if np.dot(n, out) > 0.9:                              # the front, either side of the entrance bay
            window_columns(mesh, ground, a if np.dot(a - m, d) < 0 else b, m - d * 3.6, n, levels, eave, 3.0, 1.0, False)
            window_columns(mesh, ground, m + d * 3.6, b if np.dot(b - m, d) > 0 else a, n, levels, eave, 3.0, 1.0, False)
        else:
            window_columns(mesh, ground, a, b, n, levels, eave, 3.0, 1.0, False)

    bay = [m - d * 3.2 - out * 1.0, m - d * 3.2 + out * 1.4, m + d * 3.2 + out * 1.4, m + d * 3.2 - out * 1.0]
    low, g = ground_range(ground, bay)
    add_block(mesh, orient(Polygon(bay), 1.0), low - 0.3, eave + 0.3, bid, wall="gymbrick", flat=False)
    peak = eave + 2.6
    l, r, tip = bay[1], bay[2], m + out * 1.4
    back = m - out * 4.5
    quad_facing(mesh, [(*l, eave + 0.3), (*r, eave + 0.3), (*tip, peak), (*l, eave + 0.3)], (*out, 0.0), M["gymbrick"])
    for s_, edge in ((-1, l), (1, r)):
        quad_facing(mesh, [(*(edge + d * s_ * 0.35 + out * 0.3), eave + 0.2), (*(tip + out * 0.3), peak + 0.1),
                           (*back, peak + 0.1), (*(edge + d * s_ * 0.35 - out * 4.0), eave + 0.2)],
                    (*(d * s_), 1.0), M["darkroof"])
    front = m + out * 1.4
    for z in levels[1:]:
        face_panel(mesh, front - d * 1.0, front + d * 1.0, out, z - 0.12, z + 1.87, "stone", 0.1)
        face_panel(mesh, front - d * 0.85, front + d * 0.85, out, z, z + 1.75, "win", 0.16)
    g = ground_range(ground, [front + out])[1]
    face_panel(mesh, front - d * 1.5, front + d * 1.5, out, g, g + 3.0, "stone", 0.18)
    for k in (-0.55, 0.55):
        face_panel(mesh, front + d * (k - 0.45), front + d * (k + 0.45), out, g + 0.3, g + 2.6, "win", 0.26)
    add_box(mesh, (*(front - d * 2.0 + out * 0.8), g + 3.1), (*(front + d * 2.0 + out * 0.8), g + 3.1), 1.6, 0.22,
            M["dome"])                                         # the door canopy
    for k in range(4):
        q = front + out * (0.4 + 0.45 * k)
        add_box(mesh, (*(q - d * 2.0), g - 0.4), (*(q + d * 2.0), g - 0.4), 0.45, 0.85 - 0.14 * k, M["gatewalk"])
    for x, y in spec["vents"]:
        add_post(mesh, x, y, ridge - 1.2, ridge + 0.25, 0.25, M["dome"], 8)


def add_amphitheater(mesh, spec, ground):
    """The Rufus Ballard Atwood Outdoor Amphitheater: the round stage with its curved colonnade and eight
    rows of low stone seating on the lawn bank."""
    c = np.array(spec["centre"], float)
    gz = lambda p: float(ground.at([p[0]], [p[1]])[0])
    at = lambda r, deg: c + r * np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    a0, a1 = spec["from_deg"], spec["to_deg"]
    bank = [at(spec["rows"][0] - 1.6, t) for t in np.linspace(a0, a1, 25)]
    bank += [at(spec["rows"][-1] + 1.4, t) for t in np.linspace(a1, a0, 25)]
    add_draped(mesh, Polygon(bank), ground, 0.18, M["lawn"])
    for r in spec["rows"]:
        n = max(8, int(r * math.radians(a1 - a0) / 1.4))
        pts = [at(r, t) for t in np.linspace(a0, a1, n + 1)]
        for p, q in zip(pts[:-1], pts[1:]):
            zs = [gz(p), gz(q), gz((p + q) / 2)]
            low = min(zs) - 0.3
            add_box(mesh, (*p, low), (*q, low), 0.55, max(zs) + 0.42 - low, M["gymtrim"], top=M["dome"])
        for t in (a0, a1):                                     # the stone block ending each row
            p, q = at(r, t - 1.2), at(r, t + 1.2)
            low = gz(at(r, t)) - 0.3
            add_box(mesh, (*p, low), (*q, low), 0.85, 1.1, M["stone"], top=M["dome"])

    z = gz(c)
    sr = spec["stage_r"]
    add_post(mesh, *c, z - 0.5, z + 0.35, sr + 0.35, M["gymtrim"], 32)
    add_post(mesh, *c, z + 0.35, z + 0.65, sr, M["dome"], 32)
    add_slab(mesh, [at(sr + 0.35, t) for t in range(0, 360, 12)], z + 0.35, "gymtrim")     # posts have no lids
    add_slab(mesh, [at(sr, t) for t in range(0, 360, 12)], z + 0.66, "dome")
    floor, high = z + 0.65, z + 4.7
    angles = np.linspace(95, 265, 9)
    for t in angles:
        p = at(sr - 0.9, t)
        add_post(mesh, *p, floor, floor + 0.3, 0.42, M["stone"], 10)
        add_post(mesh, *p, floor, high, 0.26, M["dome"], 10)
        add_post(mesh, *p, high - 0.22, high, 0.4, M["stone"], 10)
    for r in (sr - 1.25, sr - 0.55):                           # the curved beams over the columns
        pts = [at(r, t) for t in np.linspace(95, 265, 33)]
        for p, q in zip(pts[:-1], pts[1:]):
            add_box(mesh, (*p, high), (*q, high), 0.18, 0.3, M["stone"])
    for t in np.linspace(95, 265, 25):
        add_box(mesh, (*at(sr - 1.6, t), high + 0.3), (*at(sr - 0.2, t), high + 0.3), 0.12, 0.14, M["dome"])
    add_wall(mesh, ground, spec["wall"], 0.8, thick=0.45, mat="gymbrick")


def add_carver(mesh, spec, ground, bid):
    """George Washington Carver Hall: the long three-storey brick hall under a flat pale roof with its small
    rear bay, and the two-winged Annex with its diamond skylights, joined to it by a short corridor."""
    top = spec["main_top"]
    main = plain_block(mesh, spec["main"], ground, bid, top, roof="gymwall")
    bay = plain_block(mesh, spec["bay"], ground, bid, spec["bay_top"])
    levels = [spec["floor0"] + 2.55 * i + 0.45 for i in range(3)]
    bayp = Polygon(spec["bay"])
    for i in range(len(main)):
        a, b, out = edge_out(main, i)
        L = np.linalg.norm(b - a)
        face_panel(mesh, a, b, out, top - 0.62, top - 0.42, "stone", 0.18)
        m, d = (a + b) / 2, (b - a) / L
        door = out[0] < 0 and out[1] < 0 if L > 40 else out[1] < -0.3     # courtyard side and south-east end
        if door:
            window_columns(mesh, ground, a, m - d * 2.0, out, levels, top, 3.0, 1.5, False)
            window_columns(mesh, ground, m + d * 2.0, b, out, levels, top, 3.0, 1.5, False)
            g = ground_range(ground, [m + out])[1]
            face_panel(mesh, m - d * 1.6, m + d * 1.6, out, g, g + 3.5, "stone", 0.2)
            for k in (-0.55, 0.55):
                face_panel(mesh, m + d * (k - 0.45), m + d * (k + 0.45), out, g + 0.5, g + 2.9, "win", 0.28)
            face_panel(mesh, m - d * 0.9, m + d * 0.9, out, g + 4.0, g + 5.9, "win", 0.18)
            for k in range(4):
                q = m + out * (0.4 + 0.45 * k)
                add_box(mesh, (*(q - d * 1.9), g - 0.4), (*(q + d * 1.9), g - 0.4), 0.45, 0.95 - 0.15 * k,
                        M["gatewalk"])
        elif not bayp.contains(Point(*(m + out * 0.6))):
            window_columns(mesh, ground, a, b, out, levels, top, 3.0, 1.5, False)
    for i in range(len(bay)):
        a, b, out = edge_out(bay, i)
        if not Polygon(spec["main"]).contains(Point(*((a + b) / 2 + out * 0.6))):
            window_columns(mesh, ground, a, b, out, levels[:1], spec["bay_top"], 3.0, 1.0, False)
    axis = np.array(spec["main"][3], float) - np.array(spec["main"][0], float)
    axis /= np.linalg.norm(axis)
    for c in np.array(spec["hall_units"], float):
        add_box(mesh, (*(c - axis * 2.1), top), (*(c + axis * 2.1), top), 1.6, 0.9, M["gymtrim"])
    for c in np.array(spec["skylights"], float):
        add_box(mesh, (*(c - axis * 1.3), top), (*(c + axis * 1.3), top), 2.0, 0.45, M["stone"], top=M["win"])

    parts = {k: Polygon(v[0]) for k, v in spec["annex"].items()}
    others = lambda k: [q for j, q in parts.items() if j != k] + [Polygon(spec["main"])]
    for name, (pts, roof) in spec["annex"].items():
        ring = plain_block(mesh, pts, ground, bid, roof)
        for i in range(len(ring)):
            a, b, out = edge_out(ring, i)
            L = np.linalg.norm(b - a)
            probe = Point(*((a + b) / 2 + out * 0.5))
            if L < 2.5 or any(q.contains(probe) for q in others(name)):
                continue
            g = ground_range(ground, [a + out, (a + b) / 2 + out, b + out])[1]
            face_panel(mesh, a, b, out, g - 0.3, g + 1.0, "stone", 0.14)            # the pale base band
            window_columns(mesh, ground, a, b, out, [g + 1.6, g + 4.6], roof, 4.2 if L > 12 else 2.2, 1.1, False)
    deck = lambda p: max(v[1] for k, v in spec["annex"].items() if parts[k].contains(Point(*p)))
    for x, y in spec["diamonds"]:
        z = deck((x, y))
        add_box(mesh, (x - 0.55, y - 0.55, z), (x + 0.55, y + 0.55, z), 1.56, 0.45, M["stone"], top=M["win"])
    for p0, p1, width in spec["plant"]:
        z = deck(p0)
        add_box(mesh, (*p0, z), (*p1, z), width, 0.9, M["dome"], top=M["gymtrim"])


def entrance(mesh, ground, m, out, width=3.2, steps=4):
    """A framed glazed double door with its canopy and steps, on a wall facing `out` at m."""
    d = np.array([-out[1], out[0]])
    g = ground_range(ground, [m + out])[1]
    face_panel(mesh, m - d * width / 2, m + d * width / 2, out, g, g + 3.0, "stone", 0.18)
    for k in (-0.5, 0.5):
        face_panel(mesh, m + d * (k * width * 0.34 - width * 0.14), m + d * (k * width * 0.34 + width * 0.14), out,
                   g + 0.45, g + 2.65, "win", 0.26)
    add_box(mesh, (*(m - d * (width / 2 + 0.3) + out * 0.7), g + 3.05), (*(m + d * (width / 2 + 0.3) + out * 0.7), g + 3.05),
            1.4, 0.22, M["dome"])
    for k in range(steps):
        q = m + out * (0.4 + 0.45 * k)
        add_box(mesh, (*(q - d * (width / 2 + 0.4)), g - 0.4), (*(q + d * (width / 2 + 0.4)), g - 0.4), 0.45,
                0.4 + 0.15 * (steps - k), M["gatewalk"])


def exposed(ring, others):
    """The edges of a ring that do not run inside a neighbouring block: (a, b, outward, length)."""
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        probe = Point(*((a + b) / 2 + out * 0.5))
        if not any(q.contains(probe) for q in others):
            yield a, b, out, float(np.linalg.norm(b - a))


def add_chandler(mesh, spec, ground, bid):
    """Mildred L. W. Chandler Hall: the long four-storey brick hall under flat roofs, its low east porch and
    the two gabled west wings with their pale blue-green roofs."""
    top = spec["top"]
    levels = [spec["floor0"] + 2.65 * i + 0.6 for i in range(4)]
    polys = [Polygon(b) for b in spec["blocks"]]
    for k, pts in enumerate(spec["blocks"]):
        ring = plain_block(mesh, pts, ground, bid, top - 0.02 * k)
        for a, b, out, L in exposed(ring, polys[:k] + polys[k + 1:]):
            if L < 2.5:
                continue
            if k == 2 and out[1] < -0.7:                      # the south end door
                entrance(mesh, ground, (a + b) / 2, out)
                window_columns(mesh, ground, a, b, out, levels[1:], top, 3.2, 1.0, False)
            else:
                window_columns(mesh, ground, a, b, out, levels, top, 3.2, 1.2, False)
    porch = plain_block(mesh, spec["porch"], ground, bid, spec["porch_top"])
    for a, b, out, L in exposed(porch, polys):
        if L > 6:
            window_columns(mesh, ground, a, b, out, levels[:2], spec["porch_top"], 2.6, 1.3, False)
    for pts in spec["wings"]:
        add_gabled(mesh, pts, ground, bid, spec["eave"], spec["ridge"], roof="copper")
    for pts in spec["wings"][:2]:
        P, Q = np.array(pts[0], float), np.array(pts[1], float)
        n = np.array([-1.0, 0.0])
        window_columns(mesh, ground, P, Q, n, [levels[0]], spec["eave"], 2.2, 1.0, False)
    for x, y in spec["units"]:
        add_box(mesh, (x - 0.6, y, top), (x + 0.6, y, top), 1.2, 0.7, M["gymtrim"])


def add_hume(mesh, spec, ground, bid):
    """Edgar E. Hume Hall: rough grey stone, a grey-green hipped roof with a flat deck and three skylights,
    dormer gables, and the gabled front wing with the entrance porch."""
    eave, top = spec["eave"], spec["top"]
    A_, B_, C_, D_ = (np.array(q, float) for q in spec["main"])
    main = orient(Polygon(spec["main"]), 1.0)
    ring = list(main.exterior.coords)[:-1]
    add_block(mesh, main, ground_range(ground, ring)[0] - 0.3, eave, bid, wall="graystone", flat=False)
    centre = np.array(main.centroid.coords[0])
    outer = [np.array(q, float) for q in spec["main"]]
    outer = [q + (q - centre) / np.linalg.norm(q - centre) * 0.6 for q in outer]
    deck = [np.array(q, float) for q in spec["deck"]]
    for i in range(4):
        j = (i + 1) % 4
        n = (outer[i] + outer[j]) / 2 - centre
        n = n / np.linalg.norm(n)
        quad_facing(mesh, [(*outer[i], eave), (*outer[j], eave), (*deck[j], top), (*deck[i], top)], (*n, 1.0), M["copper"])
    quad_facing(mesh, [(*q, top) for q in deck], (0, 0, 1), M["gymroof"])
    axis = (B_ - A_) / np.linalg.norm(B_ - A_)
    for c in np.array(spec["skylights"], float):
        add_box(mesh, (*(c - axis * 1.3), top), (*(c + axis * 1.3), top), 2.6, 0.7, M["copper"], top=M["win"])
    add_gabled(mesh, spec["wing"], ground, bid, eave, spec["wing_ridge"], wall="graystone", roof="copper")
    wing = Polygon(spec["wing"])
    for c in np.array(spec["dormers"], float):                # small stone gables standing out of the roof
        out = c - centre
        out -= axis * np.dot(out, axis) if abs(np.dot(out / np.linalg.norm(out), axis)) < 0.8 else 0
        out /= np.linalg.norm(out)
        add_box(mesh, (*(c - out * 1.4), eave), (*(c + out * 0.9), eave), 2.2, 2.0, M["graystone"], top=M["copper"])
        face_panel(mesh, c + out * 0.9 - np.array([-out[1], out[0]]) * 0.5, c + out * 0.9 + np.array([-out[1], out[0]]) * 0.5,
                   out, eave + 0.5, eave + 1.6, "win", 0.12)
    levels = [spec["floor0"] + 2.85 * i + 0.5 for i in range(4)]
    for a, b, out, L in exposed(ring, []):                   # the wing hides what it covers
        face_panel(mesh, a, b, out, eave - 0.3, eave + 0.05, "stone", 0.25)
        window_columns(mesh, ground, a, b, out, levels, eave, 3.1, 1.1, False)
    wring = list(orient(wing, 1.0).exterior.coords)[:-1]
    for a, b, out, L in exposed(wring, [main]):
        P0 = np.array(spec["wing"][0], float)
        front = np.linalg.norm(a - P0) < 0.1 or np.linalg.norm(b - P0) < 0.1
        if front and abs(np.dot((b - a) / L, axis)) > 0.6:    # the gable end with the porch
            m, d = (a + b) / 2, (b - a) / L
            entrance(mesh, ground, m, out, 3.4, 6)
            g = ground_range(ground, [m + out])[1]
            for side in (-1.9, 1.9):
                q = m + d * side + out * 1.3
                add_post(mesh, *q, g - 0.2, g + 3.1, 0.3, M["graystone"], 10)
            window_columns(mesh, ground, a, b, out, levels[2:], eave, 3.0, 1.1, False)
        else:
            window_columns(mesh, ground, a, b, out, levels, eave, 2.8, 1.0, False)


def add_annexac(mesh, spec, ground, bid):
    """The Academic Annex: the small grey gabled building with its door under a green awning."""
    add_gabled(mesh, spec["outline"], ground, bid, spec["eave"], spec["ridge"], wall="gymwall", roof="gymroof", over=0.3)
    P = [np.array(q, float) for q in spec["outline"]]
    ring = list(orient(Polygon(spec["outline"]), 1.0).exterior.coords)[:-1]
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        m, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        g = ground_range(ground, [m + out])[1]
        if out[0] > 0.3 and out[1] < -0.3:                     # the south-east end
            face_panel(mesh, m - d * 0.7, m + d * 0.7, out, g, g + 2.2, "win", 0.16)
            add_box(mesh, (*(m - d * 1.2 + out * 0.6), g + 2.3), (*(m + d * 1.2 + out * 0.6), g + 2.3), 1.2, 0.18, M["flaggreen"])
        elif np.linalg.norm(b - a) > 10:
            windows_along(mesh, a, b, out, g, (0.9,), step=4.0, w=1.1, h=1.2)


def add_bell(mesh, spec, ground, bid):
    """William C. Bell Gymnasium: the tall stone gym under a low grey gable, its brick south gable, the
    lower rear block and the flat brown entrance front."""
    eave, ridge = spec["eave"], spec["ridge"]
    add_gabled(mesh, spec["main"], ground, bid, eave, ridge, wall="graystone", roof="gymroof", over=0.25)
    main = Polygon(spec["main"])
    low = [Polygon(spec["rear"]), Polygon(spec["front"])]
    ring = list(orient(main, 1.0).exterior.coords)[:-1]
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        L = np.linalg.norm(b - a)
        d, m = (b - a) / L, (a + b) / 2
        g = ground_range(ground, [a + out, m + out, b + out])[1]
        face_panel(mesh, a, b, out, g - 0.3, g + 2.2, "gymbrick", 0.14)
        if out[1] < -0.7:                                       # the south gable: brick panel up to the ridge
            face_panel(mesh, m - d * 6.0, m + d * 6.0, out, spec["low"], eave, "brownroof", 0.2)
            quad_facing(mesh, [(*(m - d * 6.0 + out * 0.2), eave), (*(m + d * 6.0 + out * 0.2), eave),
                               (*(m + out * 0.2), ridge - 0.3), (*(m - d * 6.0 + out * 0.2), eave)], (*out, 0.0), M["brownroof"])
        elif L > 20:
            n = int((L - 4) // 4.5)
            for k in range(n):
                c = a + d * (L / 2 + (k - (n - 1) / 2) * 4.5)
                face_panel(mesh, c - d * 0.75, c + d * 0.75, out, eave - 2.2, eave - 1.0, "win", 0.14)
    for pts, k in ((spec["rear"], 0), (spec["front"], 1)):
        r = plain_block(mesh, pts, ground, bid, spec["low"], wall="gymbrick" if k else "graystone",
                        roof="brownroof" if k else "gymroof")
        for a, b, out, L in exposed(r, [main]):
            if L < 6:
                continue
            g = ground_range(ground, [(a + b) / 2 + out])[1]
            if k and out[1] < -0.7:
                entrance(mesh, ground, (a + b) / 2, out, 4.0, 3)
                for s_ in (-6.0, 6.0):
                    q = (a + b) / 2 + np.array([1.0, 0.0]) * s_
                    face_panel(mesh, q - np.array([2.2, 0]), q + np.array([2.2, 0]), out, g + 1.2, g + 2.6, "win", 0.16)
            else:
                windows_along(mesh, a, b, out, g, (1.2,), step=3.6, w=1.2, h=1.3)
    for x, y in spec["vents"]:
        add_box(mesh, (x, y - 1.1, ridge - 0.5), (x, y + 1.1, ridge - 0.5), 0.8, 1.0, M["brownroof"])


def add_betty(mesh, spec, ground, bid):
    """Betty White Health Center: the two-storey brown brick block under a flat pale roof, with the tall
    brick element on its east side."""
    top = spec["top"]
    ring = plain_block(mesh, spec["outline"], ground, bid, top, roof="gymwall")
    stack = Polygon(spec["stack"])
    levels = [spec["floor0"] + 0.8, spec["floor0"] + 3.9]
    done = False
    for a, b, out, L in exposed(ring, [stack]):
        face_panel(mesh, a, b, out, top - 1.0, top - 0.75, "stone", 0.18)
        if out[0] < -0.7 and L > 8 and not done:                 # the west entrance
            m, d = (a + b) / 2, (b - a) / L
            entrance(mesh, ground, m, out)
            window_columns(mesh, ground, a, m - d * 2.4, out, levels, top, 3.2, 1.2, False)
            window_columns(mesh, ground, m + d * 2.4, b, out, levels, top, 3.2, 1.2, False)
            done = True
        elif L > 4:
            window_columns(mesh, ground, a, b, out, levels, top, 3.6, 1.2, False)
    plain_block(mesh, spec["stack"], ground, bid, spec["stack_top"], roof="brownroof")
    for x, y in spec["skylights"]:
        add_box(mesh, (x - 0.9, y + 0.25, top), (x + 0.9, y - 0.25, top), 0.7, 0.35, M["gymtrim"], top=M["win"])


def add_hill(mesh, spec, ground, bid):
    """Carl M. Hill Student Center: the stepped, angled brick blocks with cream bands, the ribbon of blue
    windows over the south terrace and the glass pyramid on the west side."""
    polys = [(Polygon(b), z) for b, z in spec["blocks"]]
    levels = [231.0 + 3.4 * i for i in range(4)]
    for k, (pts, top) in enumerate(spec["blocks"]):
        ring = plain_block(mesh, pts, ground, bid, top)
        higher = [q for j, (q, z) in enumerate(polys) if j != k and z >= top - 0.1]
        for a, b, out, L in exposed(ring, higher):
            if L < 2.5:
                continue
            face_panel(mesh, a, b, out, top - 1.15, top - 0.8, "stone", 0.16)
            probe = Point(*((a + b) / 2 + out * 0.5))
            if L > 5 and not any(q.contains(probe) for j, (q, _) in enumerate(polys) if j != k):
                g = ground_range(ground, [(a + b) / 2 + out])[1]
                window_columns(mesh, ground, a, b, out, [z for z in levels if z > g], top - 0.9, 4.2, 1.6, False)
    a, b = (np.array(q, float) for q in spec["band"])          # the ribbon of windows over the terrace
    d = (b - a) / np.linalg.norm(b - a)
    out = np.array([d[1], -d[0]])
    if out[1] > 0:
        out = -out
    face_panel(mesh, a, b, out, 238.1, 240.5, "stone", 0.2)
    L = np.linalg.norm(b - a)
    for t in np.arange(0.4, L - 1.8, 2.0):
        face_panel(mesh, a + d * t, a + d * (t + 1.7), out, 238.3, 240.3, "win", 0.3)
    pts = orient(Polygon(spec["atrium"]), 1.0)
    ring = list(pts.exterior.coords)[:-1]
    base, apex = spec["atrium_base"], spec["atrium_apex"]
    add_block(mesh, pts, ground_range(ground, ring)[0] - 0.3, base, bid, wall="win", flat=False)
    c = np.array(pts.centroid.coords[0])
    for i in range(len(ring)):
        p, q, n = edge_out(ring, i)
        quad_facing(mesh, [(*p, base), (*q, base), (*c, apex), (*p, base)], (*n, 1.0), M["win"])
        add_box(mesh, (*p, base), (*(p + (c - p) * 0.03), base), 0.2, 0.2, M["dome"])
        face_panel(mesh, p, q, n, base - 0.15, base + 0.1, "dome", 0.14)
        for t in (0.25, 0.5, 0.75):                              # glazing bars up the glass walls
            m = p + (q - p) * t
            add_post(mesh, *(m + n * 0.08), base - 7.0, base, 0.08, M["dome"], 6)


def add_hathaway(mesh, spec, ground, bid):
    """James S. Hathaway Hall: the terraced brown precast wings round a triangular court, with ribbon windows."""
    mesh_blocks = [(Polygon(b), z) for b, z in spec["blocks"]]
    for k, (pts, top) in enumerate(spec["blocks"]):
        ring = plain_block(mesh, pts, ground, bid, top, wall="precast", coping="gymwall")
        higher = [q for j, (q, z) in enumerate(mesh_blocks) if j != k and z >= top - 0.1]
        for a, b, out, L in exposed(ring, higher):
            if L < 2.0:
                continue
            g = ground_range(ground, [a + out, (a + b) / 2 + out, b + out])[1]
            d = (b - a) / L
            for i in range(6):
                z = top - 2.3 - 3.4 * i
                if z < g + 0.5:
                    break
                face_panel(mesh, a, b, out, z - 0.45, z - 0.1, "gymtrim", 0.3)          # the sunshade ledge
                face_panel(mesh, a + d * 0.3, b - d * 0.3, out, z, z + 1.0, "win", 0.14)
                for t in np.arange(2.0, L - 0.8, 2.0):
                    face_panel(mesh, a + d * t, a + d * (t + 0.12), out, z, z + 1.0, "dome", 0.2)
    plain_block(mesh, spec["court"], ground, bid, spec["court_top"], wall="precast")
    top = spec["blocks"][2][1]
    for x, y in spec["units"]:
        add_box(mesh, (x - 1.2, y - 0.6, top), (x + 1.2, y + 0.6, top), 1.8, 1.3, M["gymwall"], top=M["dome"])


def add_bradford(mesh, spec, ground, bid):
    """David H. Bradford Hall: the cluster of red brick blocks at their lidar heights under flat dark roofs."""
    polys = [(Polygon(b), z) for b, z in spec["blocks"]]
    levels = [228.7 + 3.3 * i for i in range(6)]
    for k, (pts, top) in enumerate(spec["blocks"]):
        ring = plain_block(mesh, pts, ground, bid, top)
        higher = [q for j, (q, z) in enumerate(polys) if j != k and z >= top - 0.1]
        for a, b, out, L in exposed(ring, higher):
            if L < 2.5:
                continue
            face_panel(mesh, a, b, out, top - 1.0, top - 0.78, "stone", 0.16)
            probe = Point(*((a + b) / 2 + out * 0.6))
            if L > 8 and not any(q.contains(probe) for j, (q, _) in enumerate(polys) if j != k):
                g = ground_range(ground, [(a + b) / 2 + out])[1]
                window_columns(mesh, ground, a, b, out, [z for z in levels if z > g + 0.4], top - 0.7, 3.4, 1.7, False)
    top = spec["blocks"][5][1]
    for x, y in spec["skylights"]:
        add_box(mesh, (x - 0.35, y - 0.95, top), (x + 0.35, y + 0.95, top), 1.1, 0.35, M["gymwall"], top=M["gymwall"])


def add_shauntee(mesh, spec, ground, bid):
    """W. Frank Shauntee Hall: the brick hall under one broad metal gable, its ridge south of the middle, with
    the ribbon of blue windows on the south side, the east annex and the low shed."""
    en, ridge, es = spec["eave_n"], spec["ridge"], spec["eave_s"]
    A_, B_, C_, D_ = (np.array(q, float) for q in spec["outline"])        # NW, NE, SE, SW
    W_, E_ = (np.array(q, float) for q in spec["ridge_line"])
    S0, S1 = (np.array(q, float) for q in spec["seam"])
    low = ground_range(ground, spec["outline"])[0] - 0.3
    for p, q, top, z0 in ((A_, B_, en, low), (D_, C_, es, low)):
        n = (p + q) / 2 - (W_ + E_) / 2
        quad_facing(mesh, [(*p, z0), (*q, z0), (*q, top), (*p, top)], (*n, 0.0), M["gymbrick"])
    for n0, r, s0, out in ((A_, W_, D_, W_ - E_), (B_, E_, C_, E_ - W_)):
        quad_facing(mesh, [(*n0, low), (*s0, low), (*s0, es), (*n0, en)], (*out, 0.0), M["gymbrick"])
        quad_facing(mesh, [(*n0, en), (*r, ridge), (*s0, es), (*n0, en)], (*out, 0.0), M["gymbrick"])
    zs = en + (ridge - en) * 0.62
    quad_facing(mesh, [(*A_, en), (*B_, en), (*S1, zs), (*S0, zs)], (0, 0, 1), M["darkroof"])
    quad_facing(mesh, [(*S0, zs), (*S1, zs), (*E_, ridge), (*W_, ridge)], (0, 0, 1), M["gymwall"])
    quad_facing(mesh, [(*W_, ridge), (*E_, ridge), (*C_, es), (*D_, es)], (0, 0, 1), M["gymwall"])
    d = (B_ - A_) / np.linalg.norm(B_ - A_)
    for t in np.linspace(0.08, 0.92, 9):                                   # the standing ribs of the metal roof
        a, b, c = A_ + (B_ - A_) * t, S0 + (S1 - S0) * t, W_ + (E_ - W_) * t
        for p, q, zp, zq in ((a, b, en, zs), (b, c, zs, ridge)):
            quad_facing(mesh, [(*(p - d * 0.1), zp + 0.06), (*(p + d * 0.1), zp + 0.06), (*(q + d * 0.1), zq + 0.06),
                               (*(q - d * 0.1), zq + 0.06)], (0, 0, 1), M["dome"])
    out = np.array([d[1], -d[0]])                                          # the south wall faces this way
    L = np.linalg.norm(C_ - D_)
    ds = (C_ - D_) / L
    g = ground_range(ground, [(C_ + D_) / 2 + out])[1]
    for t in np.arange(2.0, L - 2.6, 2.1):
        if 0.42 * L < t < 0.52 * L:
            continue
        face_panel(mesh, D_ + ds * t, D_ + ds * (t + 1.7), out, g + 3.6, g + 5.6, "win", 0.14)
    m = D_ + ds * (0.47 * L)
    entrance(mesh, ground, m, out, 3.0, 1)
    for pts, key in ((spec["east"], "east_top"), (spec["shed"], "shed_top")):
        plain_block(mesh, pts, ground, bid, spec[key], wall="gymbrick" if key == "east_top" else "graystone",
                    roof="gymwall" if key == "east_top" else "gymroof")


def add_asb(mesh, spec, ground, bid):
    """Julian M. Carroll Academic Services Building: pale precast piers with pebble panels and blue windows,
    stepping down in chevron terraces to the north."""
    foot = spec["footprint"]
    plain_block(mesh, foot, ground, bid, spec["base_top"], wall="gymwall", roof="darkroof")
    polys = [(Polygon(b), z) for b, z in spec["blocks"]]
    for k, (pts, top) in enumerate(spec["blocks"]):
        ring = plain_block(mesh, pts, ground, bid, top, wall="gymwall", coping="gymwall")
        higher = [q for j, (q, z) in enumerate(polys) if j != k and z >= top - 0.1]
        for a, b, out, L in exposed(ring, higher):
            if L < 3.0:
                continue
            g = ground_range(ground, [a + out, (a + b) / 2 + out, b + out])[1]
            d = (b - a) / L
            n = max(1, int(round(L / 4.4)))
            w = L / n
            for i in range(n):
                c = a + d * (w * (i + 0.5))
                if top - 1.0 > g + 1.0:
                    face_panel(mesh, c - d * (w / 2 - 0.35), c + d * (w / 2 - 0.35), out, g, top - 0.9, "pebble", 0.08)
                for j in range(5):
                    z = top - 3.0 - 3.6 * j
                    if z < g + 0.4:
                        break
                    face_panel(mesh, c - d * 0.75, c + d * 0.75, out, z - 0.1, z + 1.8, "stone", 0.12)
                    face_panel(mesh, c - d * 0.6, c + d * 0.6, out, z, z + 1.7, "win", 0.18)
            for i in range(n + 1):
                c = a + d * min(max(w * i, 0.25), L - 0.25)
                face_panel(mesh, c - d * 0.25, c + d * 0.25, out, g - 0.2, top - 0.2, "stone", 0.24)
    front = spec["blocks"][6]
    ring = list(orient(Polygon(front[0]), 1.0).exterior.coords)[:-1]
    a, b, out = max((edge_out(ring, i) for i in range(len(ring))), key=lambda e: np.dot(e[2], (-0.7, -0.7)) * np.linalg.norm(e[1] - e[0]))
    entrance(mesh, ground, (a + b) / 2, out, 4.0, 3)
    for x, y in spec["units"]:
        add_box(mesh, (x - 0.7, y, front[1]), (x + 0.7, y, front[1]), 1.2, 0.8, M["dome"])


def add_wood(mesh, spec, ground, bid):
    """Francis Marion Wood Welcome Center and Alumni House: the one-storey brick house under a brown gable."""
    eave = spec["eave"]
    add_gabled(mesh, spec["outline"], ground, bid, eave, spec["ridge"], roof="brownroof", over=0.35)
    ring = list(orient(Polygon(spec["outline"]), 1.0).exterior.coords)[:-1]
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        L = np.linalg.norm(b - a)
        d, m = (b - a) / L, (a + b) / 2
        g = ground_range(ground, [m + out])[1]
        face_panel(mesh, a, b, out, eave - 0.2, eave + 0.02, "stone", 0.14)
        if out[1] < -0.7:                                      # the front: door between two runs of windows
            entrance(mesh, ground, m, out, 2.4, 1)
            windows_along(mesh, a, m - d * 1.6, out, g, (0.9,), step=2.8, w=1.2, h=1.3)
            windows_along(mesh, m + d * 1.6, b, out, g, (0.9,), step=2.8, w=1.2, h=1.3)
        else:
            windows_along(mesh, a, b, out, g, (0.9,), step=3.4, w=1.0, h=1.3)
    x, y = spec["chimney"]
    add_box(mesh, (x - 0.5, y, eave), (x + 0.5, y, eave), 0.8, spec["ridge"] - eave + 0.9, M["gymbrick"], top=M["dome"])


def glazed_bay(mesh, ground, a, b, out, top, floor=3.4):
    """A tall white-framed glass bay up a wall, a pane to a floor."""
    g = ground_range(ground, [(a + b) / 2 + out])[1]
    face_panel(mesh, a, b, out, g, top - 0.2, "gymwall", 0.34)
    d = (b - a) / np.linalg.norm(b - a)
    z = g + 0.6
    while z + 1.5 < top - 0.3:
        face_panel(mesh, a + d * 0.3, b - d * 0.3, out, z, min(z + floor - 0.55, top - 0.5), "win", 0.4)
        z += floor


def add_younghall(mesh, spec, ground, bid):
    """Whitney Moore Young, Jr. Hall: five floors of orange brick under a gabled attic, the low glass entry
    pavilion and round brick turret at the west end, and the balcony stack on the south front."""
    g = ground_range(ground, spec["west"])[1]
    levels = [g + 1.0 + 3.3 * i for i in range(5)]
    parts = [(spec["west"], spec["top"]), (spec["mid"], spec["top"]), (spec["east"], spec["east_top"])]
    for k, (pts, top) in enumerate(parts):
        ring = plain_block(mesh, pts, ground, bid, top)
        others = [Polygon(q) for j, (q, _) in enumerate(parts) if j != k]
        for a, b, out, L in exposed(ring, others):
            if L < 2.5:
                continue
            face_panel(mesh, a, b, out, g + 3.5, g + 3.85, "stone", 0.16)
            window_columns(mesh, ground, a, b, out, levels, top - 0.3, 3.2, 1.5, False)
    add_gabled(mesh, spec["gable"], ground, bid, spec["eave"], spec["ridge"], roof="darkroof", over=0.35)
    ring = plain_block(mesh, spec["pav"], ground, bid, spec["pav_top"], wall="gymwall")
    for a, b, out, L in exposed(ring, [Polygon(spec["west"])]):
        if L > 3 and out[1] < 0:
            face_panel(mesh, a + (b - a) * 0.08, b - (b - a) * 0.08, out, g + 0.4, g + 3.2, "win", 0.18)
    cx, cy = spec["turret"]
    r = spec["turret_r"]
    tower = [[cx + r * math.cos(t), cy + r * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 17)[:-1]]
    ring = plain_block(mesh, tower, ground, bid, spec["turret_top"], coping="stone")
    for i in range(0, 16, 2):
        a, b, out = edge_out(ring, i)
        face_panel(mesh, a + (b - a) * 0.15, b - (b - a) * 0.15, out, g + 3.6, spec["turret_top"] - 0.7, "win", 0.12)
    A_, B_, C_, D_ = (np.array(q, float) for q in spec["bay"])       # the two wall corners are A, B
    out = ((C_ + D_) - (A_ + B_)) / 2
    out = out / np.linalg.norm(out)
    if out[1] > 0:
        out = -out
    d = (B_ - A_) / np.linalg.norm(B_ - A_)
    for z in levels[1:]:
        p0, p1 = A_ + out * 0.7, B_ + out * 0.7
        add_box(mesh, (*p0, z - 0.2), (*p1, z - 0.2), 1.8, 0.2, M["stone"], top=M["stone"], under=M["stone"])
        add_box(mesh, (*(A_ + out * 1.55), z), (*(B_ + out * 1.55), z), 0.08, 1.0, M["dome"])
    face_panel(mesh, A_, B_, out, levels[1], spec["top"] - 0.4, "win", 0.2)
    add_box(mesh, (*(A_ + out * 0.8), spec["top"]), (*(B_ + out * 0.8), spec["top"]), 2.2, 0.35, M["brownroof"],
            top=M["brownroof"], under=M["brownroof"])
    entrance(mesh, ground, (A_ + B_) / 2 + out * 0.3, out, 3.6, 1)


def add_thorobred(mesh, spec, ground, bid):
    """Thorobred Hall: three five-storey brick wings with white parapets and glass stair bays, and the
    single-storey wings below them. (The dark hipped roof is in pitched_roofs.)"""
    foot = Polygon(spec["footprint"])
    lows = unary_union([Polygon(a) for a in spec["low"]]).intersection(foot)
    top = spec["top"]
    tall = [q for q in getattr(foot.difference(lows), "geoms", [foot.difference(lows)]) if q.area > 2]
    low = [q for q in getattr(lows, "geoms", [lows]) if q.area > 2]
    for q in tall:
        ring = plain_block(mesh, list(q.exterior.coords)[:-1], ground, bid, top, coping="gymwall")
        for a, b, out, L in exposed(ring, []):
            if L < 2.5:
                continue
            g = ground_range(ground, [a + out, (a + b) / 2 + out, b + out])[1]
            face_panel(mesh, a, b, out, g - 0.3, g + 3.4, "gymwall", 0.06)
            window_columns(mesh, ground, a, b, out, [g + 0.9 + 3.4 * i for i in range(5)], top - 0.2, 3.1, 1.4, False)
    for q in low:
        xy = np.array(q.exterior.coords)
        t = float(ground.at(xy[:, 0], xy[:, 1]).max()) + spec["low_height_m"]
        ring = plain_block(mesh, list(q.exterior.coords)[:-1], ground, bid, t, roof="gymwall", coping="gymwall")
        for a, b, out, L in exposed(ring, tall):
            if L > 4:
                g = ground_range(ground, [(a + b) / 2 + out])[1]
                windows_along(mesh, a, b, out, g, (1.0,), step=3.6, w=1.8, h=2.2)
    ring = list(orient(foot, 1.0).exterior.coords)[:-1]
    for c, e in spec["bays"]:
        m = (np.array(c) + np.array(e)) / 2
        a, b, out = min((edge_out(ring, i) for i in range(len(ring))),
                        key=lambda v: LineString([v[0], v[1]]).distance(Point(*m)))
        d = (b - a) / np.linalg.norm(b - a)
        t = float(np.clip(np.dot(m - a, d), 2.2, max(2.2, np.linalg.norm(b - a) - 2.2)))
        glazed_bay(mesh, ground, a + d * (t - 2.0), a + d * (t + 2.0), out, top)


def add_halls(mesh, spec, ground, bid):
    """The Halls: the X-shaped brick residence hall under flat roofs, its penthouse and the south-west wing."""
    foot = Polygon(spec["footprint"])
    cut = Polygon(spec["sw_cut"])
    pent = spec["top"]
    for geom, top, floors in ((foot.difference(cut), pent, 3), (foot.intersection(cut), spec["low_top"], 1)):
        for q in (q for q in getattr(geom, "geoms", [geom]) if q.area > 3):
            ring = plain_block(mesh, list(q.exterior.coords)[:-1], ground, bid, top, coping="gymwall")
            for a, b, out, L in exposed(ring, [foot.difference(cut)] if floors == 1 else []):
                if L < 2.5:
                    continue
                g = ground_range(ground, [(a + b) / 2 + out])[1]
                base = max(g + 0.8, top - 2.4 - 3.1 * 2)
                levels = [z for z in (top - 2.4 - 3.1 * i for i in range(3)) if z > g - 1.0]
                window_columns(mesh, ground, a, b, out, levels or [base], top - 0.15, 2.7, 1.2, False)
    plain_block(mesh, spec["pent"], ground, bid, spec["pent_top"], wall="gymwall", coping="gymwall")
    plain_block(mesh, spec["swbox"], ground, bid, spec["swbox_top"], wall="gymwall", coping="gymwall")
    x, y = spec["chimney"]
    add_box(mesh, (x - 0.7, y, spec["pent_top"]), (x + 0.7, y, spec["pent_top"]), 1.4, 2.4, M["gymbrick"], top=M["dome"])
    for x, y in spec["units"]:
        z = spec["low_top"] if cut.contains(Point(x, y)) else pent
        add_box(mesh, (x - 1.1, y, z), (x + 1.1, y, z), 1.6, 1.1, M["gymwall"], top=M["dome"])


def add_jones(mesh, spec, ground, bid):
    """Paul W. L. Jones Field House: the small brick house under a ribbed metal gable, with a lean-to."""
    (A_, D_), (W_, E_), (B_, C_) = (np.array(spec[k], float) for k in ("west_eave", "ridge", "east_eave"))
    en, ridge, es = spec["west_top"], spec["ridge_top"], spec["east_top"]
    low = ground_range(ground, [A_, B_, C_, D_])[0] - 0.3
    mid = (A_ + B_ + C_ + D_) / 4
    for p, q, top in ((A_, D_, en), (B_, C_, es)):
        quad_facing(mesh, [(*p, low), (*q, low), (*q, top), (*p, top)], (*((p + q) / 2 - mid), 0.0), M["gymbrick"])
    for a, r, b, za, zb in ((A_, W_, B_, en, es), (D_, E_, C_, en, es)):
        out = (a + b) / 2 - mid
        quad_facing(mesh, [(*a, low), (*b, low), (*b, zb), (*a, za)], (*out, 0.0), M["gymbrick"])
        quad_facing(mesh, [(*a, za), (*r, ridge), (*b, zb), (*a, za)], (*out, 0.0), M["gymbrick"])
    for p, q, z in ((A_, D_, en), (B_, C_, es)):
        quad_facing(mesh, [(*p, z), (*q, z), (*E_, ridge), (*W_, ridge)], (0, 0, 1), M["metalroof"])
        d = (q - p) / np.linalg.norm(q - p)
        for t in np.linspace(0.04, 0.96, 14):
            a, b = p + (q - p) * t, W_ + (E_ - W_) * t
            quad_facing(mesh, [(*(a - d * 0.07), z + 0.05), (*(a + d * 0.07), z + 0.05),
                               (*(b + d * 0.07), ridge + 0.05), (*(b - d * 0.07), ridge + 0.05)], (0, 0, 1), M["dome"])
    plain_block(mesh, spec["lean"], ground, bid, spec["lean_top"], wall="gymwall", roof="gymwall", coping="gymwall")
    out = (C_ + D_) / 2 - mid
    out = out / np.linalg.norm(out)
    entrance(mesh, ground, (C_ + D_) / 2, out, 2.4, 1)
    out = (A_ + D_) / 2 - mid
    out = out / np.linalg.norm(out)
    g = ground_range(ground, [(A_ + D_) / 2 + out])[1]
    windows_along(mesh, A_, D_, out, g, (1.1,), step=3.6, w=1.4, h=1.2)


def add_hoop(mesh, pts, ground):
    """A hoop house: straight side walls and an arched film roof along the long axis, with ribs and end walls."""
    a0, b0, b1, a1 = (np.array(q, float) for q in pts)            # a-b is one long side
    def at(u, t, lift=0.0):
        p = (a0 + (b0 - a0) * t) * (1 - u) + (a1 + (b1 - a1) * t) * u
        return p
    g = ground_range(ground, pts)[1]
    us = np.linspace(0, 1, 13)
    hs = [g + 1.4 + 2.2 * math.sin(math.pi * u) ** 0.7 if 0 < u < 1 else g + 1.4 for u in us]
    side = (a0 - a1) / np.linalg.norm(a0 - a1)
    for u, s in ((0.0, side), (1.0, -side)):
        p, q = at(u, 0), at(u, 1)
        quad_facing(mesh, [(*p, g - 0.3), (*q, g - 0.3), (*q, g + 1.4), (*p, g + 1.4)], (*s, 0.0), M["film"])
    for (u0, h0), (u1, h1) in zip(zip(us[:-1], hs[:-1]), zip(us[1:], hs[1:])):
        quad_facing(mesh, [(*at(u0, 0), h0), (*at(u0, 1), h0), (*at(u1, 1), h1), (*at(u1, 0), h1)], (0, 0, 1), M["film"])
        for t, e in ((0.0, a0 - b0), (1.0, b0 - a0)):
            quad_facing(mesh, [(*at(u0, t), g - 0.3), (*at(u1, t), g - 0.3), (*at(u1, t), h1), (*at(u0, t), h0)],
                        (*e, 0.0), M["film"])
        for t in np.linspace(0, 1, 11):
            dt = 0.004
            t0, t1 = max(0, t - dt), min(1, t + dt)
            quad_facing(mesh, [(*at(u0, t0), h0 + 0.05), (*at(u0, t1), h0 + 0.05), (*at(u1, t1), h1 + 0.05),
                               (*at(u1, t0), h1 + 0.05)], (0, 0, 1), M["dome"])
    for t, e in ((0.0, a0 - b0), (1.0, b0 - a0)):
        p, q = at(0.38, t), at(0.62, t)
        face_panel(mesh, p, q, e / np.linalg.norm(e), g, g + 2.3, "dome", 0.06)


def add_tunnels(mesh, spec, ground, bid):
    """High Tunnel Research Complex: the four hoop houses, sheds, tank rack, solar arrays and fence."""
    for pts in spec["houses"]:
        add_hoop(mesh, pts, ground)
    for key, wall, roof in (("green", "gymwall", "teal"), ("shed", "gymwall", "darkroof")):
        g = ground_range(ground, spec[key])[1]
        add_gabled(mesh, spec[key], ground, bid, g + 2.0, g + 3.0, wall=wall, roof=roof, over=0.15)
    for x, y in spec["tanks"]:
        g = ground_range(ground, [(x, y)])[1]
        add_box(mesh, (x - 0.7, y, g - 0.1), (x + 0.7, y, g - 0.1), 1.3, 1.5, M["win"], top=M["win"])
    for x, y in spec["solar"]:
        g = ground_range(ground, [(x, y)])[1]
        for dx in (-1.8, 1.8):
            add_post(mesh, x + dx, y, g - 0.2, g + 1.8, 0.1, M["dome"], 8)
        quad_facing(mesh, [(x - 2.6, y - 2.2, g + 1.1), (x + 2.6, y - 2.2, g + 1.1), (x + 2.6, y + 1.8, g + 2.9),
                           (x - 2.6, y + 1.8, g + 2.9)], (0, -0.4, 1), M["win"])
        quad_facing(mesh, [(x - 2.6, y - 2.2, g + 1.08), (x + 2.6, y - 2.2, g + 1.08), (x + 2.6, y + 1.8, g + 2.88),
                           (x - 2.6, y + 1.8, g + 2.88)], (0, 0.4, -1), M["dome"])
    ring = [*spec["fence"], spec["fence"][0]]
    add_rail(mesh, ring, [ground_range(ground, [q])[1] for q in ring], "dome", 1.5)


def add_president(mesh, spec, ground, bid):
    """Hillcrest, the President's House: white wings under steep tile gables, the columned front porch,
    chimneys and the tall bay windows of the north-west wing."""
    names = ["sw", "main", "nw_a", "nw_b", "ne", "porch_gable"]
    polys = {k: Polygon(spec[k]) for k in names}
    g = ground_range(ground, spec["main"])[1]
    for k in names:
        eave, ridge = spec["levels"][k]
        add_gabled(mesh, spec[k], ground, bid, eave, ridge, wall="gymwall", roof="tileroof", over=0.35)
        ring = list(orient(polys[k], 1.0).exterior.coords)[:-1]
        for a, b, out, L in exposed(ring, [q for j, q in polys.items() if j != k]):
            if L < 2.4:
                continue
            rows = (0.9, 3.8) if eave - g > 4.8 else (0.9,)
            windows_along(mesh, a, b, out, ground_range(ground, [(a + b) / 2 + out])[1], rows, step=2.5, w=1.0, h=1.4)
    for (x, y), wing in zip(spec["chimneys"], ("nw_a", "ne", "main")):
        top = spec["levels"][wing][1] + 0.9
        add_box(mesh, (x - 0.55, y, g + 3.0), (x + 0.55, y, g + 3.0), 0.9, top - g - 3.0, M["gymwall"], top=M["dome"])
        add_box(mesh, (x - 0.7, y, top), (x + 0.7, y, top), 1.1, 0.2, M["dome"], top=M["dome"], under=M["dome"])
    a, b = (np.array(q, float) for q in (spec["porch"][2], spec["porch"][3]))     # the front edge of the porch
    for t in np.linspace(0.04, 0.96, 4):
        x, y = a + (b - a) * t
        add_post(mesh, x, y, g - 0.1, g + 5.2, 0.2, M["gymwall"], 10)
    add_box(mesh, (*a, g + 5.2), (*b, g + 5.2), 0.7, 0.45, M["gymwall"], top=M["gymwall"], under=M["gymwall"])
    mid = (np.array(spec["porch"][0]) + np.array(spec["porch"][1])) / 2
    out = (a + b) / 2 - mid
    entrance(mesh, ground, mid + out * 0.3, out / np.linalg.norm(out), 2.4, 1)
    a, b = (np.array(q, float) for q in spec["bay"])
    d = (b - a) / np.linalg.norm(b - a)
    out = np.array([d[1], -d[0]])
    if out[0] > 0:
        out = -out
    for t in np.linspace(0.14, 0.86, 4):
        m = a + (b - a) * t
        face_panel(mesh, m - d * 0.65, m + d * 0.65, out, g + 0.5, g + 3.0, "stone", 0.2)
        face_panel(mesh, m - d * 0.5, m + d * 0.5, out, g + 0.65, g + 2.85, "win", 0.28)


def add_aqualab(mesh, spec, ground, bid):
    """Aquaculture Production & Technology Lab: dark green metal sheds under white ribbed roofs, with the
    feed silo, the white container and the small green shed beside them."""
    add_gabled(mesh, spec["north"], ground, bid, 214.5, 215.0, wall="greenmetal", roof="film", over=0.2)
    A_, B_, C_, D_ = (np.array(q, float) for q in spec["hall"])     # A-B the north-west end, D-C the south-east
    low = ground_range(ground, spec["hall"])[0] - 0.3
    sw, ne, ridge = 214.9, 216.0, 217.3
    R0, R1 = A_ + (B_ - A_) * 0.8, D_ + (C_ - D_) * 0.8
    mid = (A_ + B_ + C_ + D_) / 4
    for p, q, top in ((A_, D_, sw), (B_, C_, ne)):
        quad_facing(mesh, [(*p, low), (*q, low), (*q, top), (*p, top)], (*((p + q) / 2 - mid), 0.0), M["greenmetal"])
    for a, r, b in ((A_, R0, B_), (D_, R1, C_)):
        out = (a + b) / 2 - mid
        quad_facing(mesh, [(*a, low), (*b, low), (*b, ne), (*a, sw)], (*out, 0.0), M["greenmetal"])
        quad_facing(mesh, [(*a, sw), (*r, ridge), (*b, ne), (*a, sw)], (*out, 0.0), M["greenmetal"])
    for p, q, z in ((A_, D_, sw), (B_, C_, ne)):
        quad_facing(mesh, [(*p, z), (*q, z), (*R1, ridge), (*R0, ridge)], (0, 0, 1), M["film"])
        d = (q - p) / np.linalg.norm(q - p)
        for t in np.linspace(0.05, 0.95, 12):
            a, b = p + (q - p) * t, R0 + (R1 - R0) * t
            quad_facing(mesh, [(*(a - d * 0.08), z + 0.05), (*(a + d * 0.08), z + 0.05),
                               (*(b + d * 0.08), ridge + 0.05), (*(b - d * 0.08), ridge + 0.05)], (0, 0, 1), M["dome"])
    plain_block(mesh, spec["sw"], ground, bid, 213.4, wall="greenmetal", roof="film", coping="film")
    plain_block(mesh, spec["link"], ground, bid, 213.7, wall="greenmetal", roof="film", coping="film")
    add_gabled(mesh, spec["se"], ground, bid, 213.9, 215.3, wall="greenmetal", roof="film", over=0.25)
    others = [Polygon(spec[k]) for k in ("hall", "link", "se")]
    ring = list(orient(Polygon(spec["sw"]), 1.0).exterior.coords)[:-1]
    for a, b, out, L in exposed(ring, others):
        if L > 8 and out[1] < 0:                               # the parking side: two doors and small windows
            d = (b - a) / L
            g = ground_range(ground, [(a + b) / 2 + out])[1]
            for t in (0.12, 0.72):
                face_panel(mesh, a + d * (L * t), a + d * (L * t + 1.2), out, g, g + 2.3, "gymwall", 0.14)
            for t in (0.3, 0.52, 0.88):
                face_panel(mesh, a + d * (L * t), a + d * (L * t + 2.0), out, g + 1.5, g + 2.5, "win", 0.14)
    a, b, out = max((edge_out(list(orient(Polygon(spec["hall"]), 1.0).exterior.coords)[:-1], i) for i in range(4)),
                    key=lambda e: np.dot(e[2], (-0.8, 0.5)))
    g = ground_range(ground, [(a + b) / 2 + out])[1]
    face_panel(mesh, a + (b - a) * 0.3, a + (b - a) * 0.55, out, g, g + 3.6, "gymwall", 0.12)      # roll-up door
    x, y = spec["silo"]
    g = ground_range(ground, [(x, y)])[1]
    tower = [[x + 1.7 * math.cos(t), y + 1.7 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 13)[:-1]]
    plain_block(mesh, tower, ground, bid, g + 4.2, wall="metalroof", roof="darkroof", coping="dome")
    plain_block(mesh, spec["container"], ground, bid, g + 2.6, wall="gymwall", roof="film", coping="film")
    plain_block(mesh, spec["shed"], ground, bid, g + 2.3, wall="greenmetal", roof="teal", coping="teal")


def add_springhouse(mesh, spec, ground):
    """The Historic Spring House: a small stone house under a grey pyramid roof, in the woods."""
    pts = spec["house"]
    g = ground_range(ground, pts)[1]
    eave = g + spec["eave_m"]
    bid = 0
    ring = plain_block(mesh, pts, ground, bid, eave, wall="graystone", roof="graystone", coping="stone")
    c = np.mean(np.array(ring), axis=0)
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        tip = (*c, eave + spec["rise_m"])
        quad_facing(mesh, [(*(a + out * 0.3), eave + 0.1), (*(b + out * 0.3), eave + 0.1), tip, tip],
                    (*out, 1.0), M["gymroof"])
    a, b, out = min((edge_out(ring, i) for i in range(len(ring))), key=lambda e: e[2][1])
    m, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
    foot = ground_range(ground, [m + out * 0.5])[1]
    face_panel(mesh, m - d * 0.6, m + d * 0.6, out, foot, max(foot + 1.8, g + 2.0), "win", 0.16)
    plain_block(mesh, spec["annex"], ground, bid, g + 1.5, wall="graystone", roof="darkroof", coping="darkroof")


def add_aquasite(mesh, spec, ground):
    """The aquaculture yard west of the baseball field: the Pole Barn, the arched Classroom, the Nutrition
    Laboratory, the Fish Hatchery Building and two sheds by the research ponds."""
    bid = 0

    def doors_windows(pts, others=(), sill=0.9, step=4.0):
        ring = list(orient(Polygon(pts), 1.0).exterior.coords)[:-1]
        for a, b, out, L in exposed(ring, [Polygon(o) for o in others]):
            g = ground_range(ground, [(a + b) / 2 + out])[1]
            if L > 6:
                windows_along(mesh, a, b, out, g, (sill,), step=step, w=1.1, h=1.1)
        a, b, out = min((edge_out(ring, i) for i in range(len(ring))), key=lambda e: e[2][1])      # south end
        m, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        g = ground_range(ground, [m + out])[1]
        face_panel(mesh, m - d * 0.7, m + d * 0.7, out, g, g + 2.3, "win", 0.22)

    # Pole Barn: light metal gable, tan walls, a small lean-to on the east
    add_gabled(mesh, spec["pole"], ground, bid, 217.0, 219.3, wall="precast", roof="film", over=0.35)
    plain_block(mesh, spec["pole_annex"], ground, bid, 215.9, wall="precast", roof="film", coping="dome")
    doors_windows(spec["pole"], [spec["pole_annex"]])

    # Nutrition Laboratory: white walls under one roof slope, rising to the east
    A, B, C, D = (np.array(q, float) for q in spec["nutrition"])        # A-B north end, C-D south end
    low = ground_range(ground, spec["nutrition"])[0] - 0.3
    west, east = 217.6, 219.8
    mid = (A + B + C + D) / 4
    for p, q, zp, zq in ((A, B, west, east), (B, C, east, east), (C, D, east, west), (D, A, west, west)):
        quad_facing(mesh, [(*p, low), (*q, low), (*q, zq), (*p, zp)], (*((p + q) / 2 - mid), 0.0), M["gymwall"])
    lift = [(*(p + (p - mid) / np.linalg.norm(p - mid) * 0.4), z) for p, z in
            ((A, west + 0.08), (B, east + 0.08), (C, east + 0.08), (D, west + 0.08))]
    quad_facing(mesh, lift, (0, 0, 1), M["film"])
    quad_facing(mesh, lift, (0, 0, -1), M["dome"])
    ring = list(orient(Polygon([A, B, C, D]), 1.0).exterior.coords)[:-1]
    for a, b, out, L in exposed(ring, []):
        if L > 15:
            windows_along(mesh, a, b, out, ground_range(ground, [(a + b) / 2 + out])[1], (0.9,), step=3.6, w=1.1, h=1.1)

    # Classroom: a long white barrel vault in five bays of slightly different width and height
    A, B, C, D = (np.array(q, float) for q in spec["classroom"])        # A-B north end, D-C south end
    low = ground_range(ground, spec["classroom"])[0] - 0.3
    eave = 216.4
    us = np.linspace(0, 1, 13)
    crowns = (218.7, 219.0, 219.4, 219.7, 220.0)
    axis = (D + C - A - B) / np.linalg.norm(D + C - A - B)
    for k, crown in enumerate(crowns):
        w, e = [A + (D - A) * (k + f) / 5 for f in (0, 1)], [B + (C - B) * (k + f) / 5 for f in (0, 1)]
        pinch = (0.0, 0.05, 0.02, 0.04, 0.0)[k]
        w, e = ([p + (q - p) * pinch / 2 for p, q in zip(w, e)], [q - (q - p) * pinch / 2 for p, q in zip(w, e)])
        hs = [eave + (crown - eave) * math.sin(math.pi * u) ** 0.6 if 0 < u < 1 else eave for u in us]
        at = lambda u, t: w[t] + (e[t] - w[t]) * u
        for (u0, h0), (u1, h1) in zip(zip(us[:-1], hs[:-1]), zip(us[1:], hs[1:])):
            quad_facing(mesh, [(*at(u0, 0), h0), (*at(u0, 1), h0), (*at(u1, 1), h1), (*at(u1, 0), h1)], (0, 0, 1), M["film"])
            for t, out in ((0, -axis), (1, axis)):                      # the arched face of each bay
                quad_facing(mesh, [(*at(u0, t), low), (*at(u1, t), low), (*at(u1, t), h1), (*at(u0, t), h0)],
                            (*out, 0.0), M["gymwall"])
                quad_facing(mesh, [(*at(u0, t), h0), (*at(u1, t), h1), (*at(u1, t), h1 + 0.18), (*at(u0, t), h0 + 0.18)],
                            (*out, 0.0), M["dome"])
        for side, a, b in ((-1, w[0], w[1]), (1, e[0], e[1])):
            out = np.array([axis[1], -axis[0]])
            if np.dot(out, B - A) * side < 0:
                out = -out
            quad_facing(mesh, [(*a, low), (*b, low), (*b, eave), (*a, eave)], (*out, 0.0), M["gymwall"])
            windows_along(mesh, a, b, out, ground_range(ground, [(a + b) / 2 + out])[1], (0.8,), step=3.4, w=1.0, h=1.0)
    m, d = (D + C) / 2, (C - D) / np.linalg.norm(C - D)
    g = ground_range(ground, [m + axis])[1]
    face_panel(mesh, m - d * 0.8, m + d * 0.8, axis, g, g + 2.4, "win", 0.12)

    # Fish Hatchery Building: tan walls, pale flat roofs, and the low wing running west
    for key, top, others in (("hat_n", 215.5, ["hat_s"]), ("hat_s", 215.7, ["hat_n", "hat_w"]), ("hat_w", 214.7, ["hat_s"])):
        plain_block(mesh, spec[key], ground, bid, top, wall="precast", roof="film", coping="dome")
        doors_windows(spec[key], [spec[o] for o in others], step=4.5)

    add_hoop(mesh, [spec["shed_a"][0], spec["shed_a"][3], spec["shed_a"][2], spec["shed_a"][1]], ground)
    add_hoop(mesh, [spec["shed_b"][0], spec["shed_b"][3], spec["shed_b"][2], spec["shed_b"][1]], ground)


def add_fieldhouse(mesh, spec, ground, bid):
    """Alumni Stadium Field House: a long brick building under a flat taupe roof, blue windows and the
    canopied doors on the Athletic Drive side."""
    ring = list(orient(Polygon(spec["footprint"]), 1.0).exterior.coords)[:-1]
    g = ground_range(ground, ring)[1]
    top = g + spec["eave_m"]
    plain_block(mesh, ring, ground, bid, top, wall="gymbrick", roof="graystone", coping="dome")
    long = [i for i in range(len(ring)) if np.linalg.norm(np.subtract(ring[(i + 1) % len(ring)], ring[i])) > 30]
    for i in long:
        a, b, out = edge_out(ring, i)
        L = np.linalg.norm(b - a)
        d = (b - a) / L
        street = out[1] < 0                                             # the south-east face
        doors = (0.32, 0.45, 0.58) if street else ()
        gz = ground_range(ground, [a + out, b + out, (a + b) / 2 + out])[1]
        for k in range(int(L // 4.2)):
            t = (k + 0.5) / int(L // 4.2)
            if all(abs(t - q) > 0.05 for q in doors):
                m = a + d * (L * t)
                face_panel(mesh, m - d * 0.8, m + d * 0.8, out, gz + 1.4, gz + 2.7, "win", 0.14)
        for q in doors:
            m = a + d * (L * q)
            face_panel(mesh, m - d * 1.0, m + d * 1.0, out, gz, gz + 2.5, "win", 0.12)
            p0, p1 = m - d * 1.7 + out * 1.0, m + d * 1.7 + out * 1.0
            add_box(mesh, (*p0, gz + 2.8), (*p1, gz + 2.8), 2.0, 0.25, M["dome"], top=M["graystone"], under=M["dome"])
            for p in (p0 + out * 0.8, p1 + out * 0.8):
                add_post(mesh, float(p[0]), float(p[1]), gz - 0.1, gz + 2.8, 0.09, M["dome"], 8)


def resample(line, n):
    pts = np.array(line, float)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])], axis=1)


def add_grandstand(mesh, spec, ground, bid):
    """Alumni Stadium Complex: the curved stand of stepped seating with its bench rows and stairways, the
    openings in the deck, the press box along the back and the white columns behind."""
    N, ROWS = 25, 12
    inner, outer = resample(spec["inner"], N), resample(spec["outer"], N)
    g = ground_range(ground, [*spec["inner"], *spec["outer"]])[1]
    low = ground_range(ground, [*spec["inner"], *spec["outer"]])[0] - 0.3
    z = [g + 1.2 + 6.8 * i / (ROWS - 1) for i in range(ROWS)]
    at = lambda s_, u: inner[s_] + (outer[s_] - inner[s_]) * u
    mid = (inner + outer).mean(axis=0) / 2

    def flat(a, b, c, d, za, zb, zc, zd, want, mat):
        quad_facing(mesh, [(*a, za), (*b, zb), (*c, zc), (*d, zd)], want, M[mat])

    for s_ in range(N - 1):
        back = (at(s_, 1) + at(s_ + 1, 1)) / 2 - (at(s_, 0) + at(s_ + 1, 0)) / 2
        seated = 0.36 < (s_ + 0.5) / (N - 1) < 0.64
        for i in range(ROWS):
            u0, u1 = i / ROWS, (i + 1) / ROWS
            a, b, c, d = at(s_, u0), at(s_ + 1, u0), at(s_ + 1, u1), at(s_, u1)
            flat(a, b, c, d, z[i], z[i], z[i], z[i], (0, 0, 1), "film")
            below = z[i - 1] if i else low
            flat(a, b, b, a, below, below, z[i], z[i], (*-back, 0.0), "gymwall")
            e, f = at(s_, u0 + 0.35 / ROWS), at(s_ + 1, u0 + 0.35 / ROWS)      # the bench on this row
            h, j = at(s_, u0 + 0.7 / ROWS), at(s_ + 1, u0 + 0.7 / ROWS)
            flat(e, f, j, h, z[i] + 0.12, z[i] + 0.12, z[i] + 0.12, z[i] + 0.12, (0, 0, 1),
                 "darkroof" if seated else "metalroof" if i % 2 else "dome")
        flat(at(s_, 1), at(s_ + 1, 1), at(s_ + 1, 1), at(s_, 1), low, low, z[-1] + 1.0, z[-1] + 1.0,
             (*back, 0.0), "gymwall")                                             # back wall and parapet
        flat(at(s_, 1), at(s_ + 1, 1), at(s_ + 1, 1), at(s_, 1), z[-1], z[-1], z[-1] + 1.0, z[-1] + 1.0,
             (*-back, 0.0), "gymwall")
    for s_, out in ((0, inner[0] - inner[1]), (N - 1, inner[-1] - inner[-2])):
        for i in range(ROWS):
            a, b = at(s_, i / ROWS), at(s_, (i + 1) / ROWS)
            flat(a, b, b, a, low, low, z[i], z[i], (*out, 0.0), "gymwall")
    for s_ in (3, 8, 16, 21):                                                     # openings in the deck
        for i in (6, 7):
            a, b = at(s_, (i + 0.1) / ROWS), at(s_ + 1, (i + 0.1) / ROWS)
            c, d = at(s_ + 1, (i + 0.95) / ROWS), at(s_, (i + 0.95) / ROWS)
            flat(a, b, c, d, z[i] + 0.2, z[i] + 0.2, z[i] + 0.2, z[i] + 0.2, (0, 0, 1), "win")
    for s_ in (6, 12, 18):                                                        # stairways up the rows
        d_ = (inner[s_ + 1] - inner[s_]) / np.linalg.norm(inner[s_ + 1] - inner[s_]) * 0.8
        for i in range(ROWS):
            a, b = at(s_, i / ROWS), at(s_, (i + 1) / ROWS)
            flat(a - d_, a + d_, b + d_, b - d_, z[i] + 0.16, z[i] + 0.16, z[i] + 0.16, z[i] + 0.16, (0, 0, 1), "gymwall")
    for s_ in range(9, 15):                                                       # the press box
        a, b = at(s_, 0.82), at(s_ + 1, 0.82)
        c, d = at(s_ + 1, 1.04), at(s_, 1.04)
        base, top = z[-3], z[-1] + 3.4
        for p, q in ((a, b), (b, c), (c, d), (d, a)):
            if (p is b and s_ < 14) or (p is d and s_ > 9):
                continue                                                          # joins between the bays
            out = (p + q) / 2 - (a + b + c + d) / 4
            flat(p, q, q, p, base, base, top, top, (*out, 0.0), "precast")
            flat(p + out * 0.02, q + out * 0.02, q + out * 0.02, p + out * 0.02,
                 top - 1.7, top - 1.7, top - 0.6, top - 0.6, (*out, 0.0), "win")
        flat(a, b, c, d, top, top, top, top, (0, 0, 1), "graystone")
    for s_ in range(1, N - 1, 2):                                                 # white columns at the back
        out = (outer[s_] - inner[s_]) / np.linalg.norm(outer[s_] - inner[s_])
        x, y = outer[s_] + out * 1.3
        add_post(mesh, float(x), float(y), ground_range(ground, [(x, y)])[0] - 0.2, z[-1] + 0.6, 0.22, M["dome"], 8)
        add_box(mesh, (*outer[s_], z[-1] + 0.4), (x, y, z[-1] + 0.4), 0.3, 0.25, M["dome"], top=M["dome"], under=M["dome"])


def add_ballpark(mesh, spec, ground):
    """The baseball field: covered dugouts, the backstop net and press box behind home plate, a small
    bleacher, the batting cages, the outfield shed, the outfield fence and a flag pole."""
    at = lambda q: ground_range(ground, [q])[1]

    def netting(line, height, post=3.0, tiers=(0.55, 1.0)):
        for p, q in zip(line[:-1], line[1:]):
            p, q = np.array(p, float), np.array(q, float)
            n = max(int(np.linalg.norm(q - p) // post), 1)
            pts = [p + (q - p) * k / n for k in range(n + 1)]
            for x, y in pts:
                add_post(mesh, float(x), float(y), at((x, y)) - 0.2, at((x, y)) + height, 0.08, M["metalroof"], 6)
            for a, b in zip(pts[:-1], pts[1:]):
                for t in tiers:
                    add_box(mesh, (*a, at(a) + height * t), (*b, at(b) + height * t), 0.07, 0.07, M["metalroof"],
                            top=M["metalroof"], under=M["metalroof"])

    for pts in spec["dugouts"]:                       # open toward the diamond: back, sides, roof, bench
        a, b, c, d = (np.array(q, float) for q in pts)
        g = ground_range(ground, pts)[1]
        if np.linalg.norm((a + d) / 2 - (258.0, -1015.0)) < np.linalg.norm((b + c) / 2 - (258.0, -1015.0)):
            a, b, c, d = b, a, d, c                   # keep b-c as the field side
        for p, q in ((a, d), (a, b), (d, c)):
            add_box(mesh, (*p, g - 0.1), (*q, g - 0.1), 0.25, 2.3, M["greenmetal"], top=M["greenmetal"])
        mid = (a + b + c + d) / 4
        roof = [(*(p + (p - mid) / np.linalg.norm(p - mid) * 0.35), z) for p, z in
                ((a, g + 2.45), (b, g + 2.75), (c, g + 2.75), (d, g + 2.45))]
        quad_facing(mesh, roof, (0, 0, 1), M["greenmetal"])
        quad_facing(mesh, roof, (0, 0, -1), M["dome"])
        add_box(mesh, (*(a * 0.6 + b * 0.4), g), (*(d * 0.6 + c * 0.4), g), 0.5, 0.45, M["dome"], top=M["dome"])
        netting([b, c], 1.1, post=2.0, tiers=(1.0,))
    box = spec["pressbox"]
    g = ground_range(ground, box)[1]
    ring = plain_block(mesh, box, ground, 0, g + 2.8, wall="gymwall", roof="graystone", coping="greenmetal")
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        face_panel(mesh, a, b, out, g, g + 0.7, "greenmetal", 0.16)
        if out[1] > 0.5:                              # the window row looking at home plate
            face_panel(mesh, a + (b - a) * 0.06, a + (b - a) * 0.94, out, g + 1.4, g + 2.4, "win", 0.18)
    netting(spec["backstop"], 7.0, post=2.6, tiers=(0.18, 0.4, 0.62, 0.82, 1.0))
    a, b, c, d = (np.array(q, float) for q in spec["bleacher"])
    g = ground_range(ground, spec["bleacher"])[1]
    for i in range(4):                                # rows rising away from the field
        p, q = a + (d - a) * (i + 0.5) / 4, b + (c - b) * (i + 0.5) / 4
        add_box(mesh, (*p, g), (*q, g), 0.75, 0.45 + 0.4 * i, M["dome"], top=M["film"])
    add_gabled(mesh, spec["shed"], ground, 0, ground_range(ground, spec["shed"])[1] + 2.5,
               ground_range(ground, spec["shed"])[1] + 3.3, wall="greenmetal", roof="precast", over=0.25)
    for p, q in spec["cages"]:
        p, q = np.array(p, float), np.array(q, float)
        d = (q - p) / np.linalg.norm(q - p)
        side = np.array([d[1], -d[0]]) * 2.0
        for line in ([p - side, q - side], [p + side, q + side], [p - side, p + side], [q - side, q + side]):
            netting(line, 3.2, post=3.2, tiers=(1.0,))
    netting(spec["fence"], 2.4, post=4.0, tiers=(0.5, 1.0))
    x, y = spec["flag"]
    g = at((x, y))
    add_post(mesh, x, y, g - 0.2, g + 10.0, 0.14, M["dome"], 8)
    add_box(mesh, (x + 0.15, y, g + 8.6), (x + 2.4, y - 0.2, g + 8.6), 0.08, 1.3, M["gymbrick"])


def add_stableclub(mesh, spec, ground):
    """Stable Club Complex: the teal hall under a peaked roof, white arched windows along its field side."""
    pts = spec["corners"]
    g = ground_range(ground, pts)[1]
    add_gabled(mesh, pts, ground, 0, g + 3.4, g + 5.8, wall="teal", roof="teal", over=0.35)
    A, B, C, D = (np.array(q, float) for q in pts)
    mid = (A + B + C + D) / 4
    for a, b, n, door in ((D, A, 6, False), (B, C, 6, False), (A, B, 2, True), (C, D, 2, True)):
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])
        if np.dot(out, (a + b) / 2 - mid) < 0:
            out = -out
        L = np.linalg.norm(b - a)
        for k in range(n):
            m = a + d * (L * (k + 0.5) / n)
            face_panel(mesh, m - d * 0.85, m + d * 0.85, out, g + 0.3, g + 2.2, "gymwall", 0.14)
            for j, half in enumerate((0.8, 0.66, 0.42)):                  # the rounded head of the arch
                face_panel(mesh, m - d * half, m + d * half, out, g + 2.2 + j * 0.2, g + 2.4 + j * 0.2, "gymwall", 0.14)
            face_panel(mesh, m - d * 0.6, m + d * 0.6, out, g + 0.3 if door else g + 0.8, g + 2.3, "win", 0.2)
    r0, r1 = (A + B) / 2, (C + D) / 2                                    # white ridge cap
    add_box(mesh, (*r0, g + 5.8), (*r1, g + 5.8), 0.35, 0.18, M["dome"], top=M["dome"])


def add_redbarn(mesh, spec, ground, bid):
    """Red Barn: red walls under a two-tone pale gable roof, a white-trimmed sliding door on the south end."""
    pts = spec["corners"]
    g = ground_range(ground, pts)[1]
    add_gabled(mesh, pts, ground, bid, g + 4.6, g + 7.4, wall="barnred", roof="metalroof", over=0.5)
    A, B, C, D = (np.array(q, float) for q in pts)
    mid = (A + B + C + D) / 4
    for a, b in ((A, B), (C, D)):                       # the two gable ends carry a white door and trim
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])
        if np.dot(out, (a + b) / 2 - mid) < 0:
            out = -out
        m = (a + b) / 2
        if m[1] < mid[1]:                               # the south end only
            face_panel(mesh, m - d * 3.0, m + d * 3.0, out, g, g + 3.6, "dome", 0.14)
            face_panel(mesh, m - d * 2.6, m + d * 2.6, out, g, g + 3.3, "barnred", 0.2)
            face_panel(mesh, m - d * 0.1, m + d * 0.1, out, g, g + 3.3, "dome", 0.24)
    for a, b in ((B, C), (D, A)):                       # a white stripe low along the long walls
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])
        if np.dot(out, (a + b) / 2 - mid) < 0:
            out = -out
        face_panel(mesh, a, b, out, g, g + 0.5, "dome", 0.1)


def add_motorpool(mesh, spec, ground, bid):
    """Motor Pool: a big light-walled hall under a grey gable roof, with a lower flat-roofed annex and a window row."""
    g = ground_range(ground, spec["main"])[1]
    add_gabled(mesh, spec["main"], ground, bid, g + 4.4, g + 7.0, wall="precast", roof="metalroof", over=0.5)
    ga = ground_range(ground, spec["annex"])[1]
    ring = plain_block(mesh, spec["annex"], ground, bid, ga + 3.4, wall="precast", roof="graystone", coping="gymtrim")
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        if np.linalg.norm(b - a) > 6 and out[0] > 0.2 and out[1] < 0.8:
            face_panel(mesh, a + (b - a) * 0.15, a + (b - a) * 0.85, out, ga + 1.4, ga + 2.5, "win", 0.15)


def add_chappell(mesh, spec, ground, bid):
    """Roy M. Chappell Community Education Center: one storey, brick below a white band, beige siding above,
    a brown hipped roof and a gable-fronted entrance bay in the middle of the south-west wall."""
    P = [np.array(q, float) for q in spec["main"]]
    g = ground_range(ground, spec["main"])[1]
    eave, ridge = g + 3.7, g + 6.4
    poly = orient(Polygon(P), 1.0)
    ring = list(poly.exterior.coords)[:-1]
    add_block(mesh, poly, ground_range(ground, ring)[0] - 0.3, eave, bid, wall="gymbrick", flat=False)
    centre = sum(P) / 4
    P0, P1, P2, P3 = P
    axis = (P1 - P0) / np.linalg.norm(P1 - P0)
    nrm = np.array([-axis[1], axis[0]])
    half = abs(np.dot(P3 - P0, nrm)) / 2
    m0, m1 = (P0 + P3) / 2 + axis * half, (P1 + P2) / 2 - axis * half
    over = 0.5

    def eave_pt(c):
        s_a = 1.0 if np.dot(c - centre, axis) > 0 else -1.0
        s_n = 1.0 if np.dot(c - centre, nrm) > 0 else -1.0
        return c + axis * s_a * over + nrm * s_n * over

    E0, E1, E2, E3 = (eave_pt(c) for c in P)
    z0 = eave - 0.35
    for quad in ([(*E0, z0), (*E1, z0), (*m1, ridge), (*m0, ridge)],
                 [(*E3, z0), (*E2, z0), (*m1, ridge), (*m0, ridge)],
                 [(*E3, z0), (*E0, z0), (*m0, ridge), (*E3, z0)],
                 [(*E1, z0), (*E2, z0), (*m1, ridge), (*E1, z0)]):
        quad_facing(mesh, quad, (0, 0, 1), M["precast"])
    add_box(mesh, (*m0, ridge), (*m1, ridge), 0.3, 0.16, M["precast"], top=M["precast"])
    # the entrance bay
    A, B, Bi, Ai = (np.array(q, float) for q in spec["bay"])
    gb = ground_range(ground, spec["bay"])[1]
    ring2 = list(orient(Polygon([A, B, Bi, Ai]), 1.0).exterior.coords)[:-1]
    add_block(mesh, orient(Polygon([A, B, Bi, Ai]), 1.0), ground_range(ground, ring2)[0] - 0.3, eave, bid, wall="gymbrick", flat=False)
    mid = (A + B) / 2
    d = (B - A) / np.linalg.norm(B - A)
    out = np.array([d[1], -d[0]])
    if np.dot(out, mid - centre) < 0:
        out = -out
    inner = (Ai + Bi) / 2
    for p, q in ((A, B),):
        quad_facing(mesh, [(*p, eave), (*q, eave), (*mid, eave + 2.0), (*p, eave)], (*out, 0.0), M["pebble"])
    rA, rB = A - d * 0.35 + out * 0.5, B + d * 0.35 + out * 0.5
    ridge_out, ridge_in = mid + out * 0.5, inner
    for p, q, s in ((rA, A + (Ai - A) * 1.0 - d * 0.35, -1), (rB, B + (Bi - B) * 1.0 + d * 0.35, 1)):
        quad_facing(mesh, [(*p, eave - 0.3), (*q, eave - 0.3), (*ridge_in, eave + 2.0), (*ridge_out, eave + 2.0)], (0, 0, 1), M["precast"])
    # white band, siding and windows on every long and short wall
    for ringpts, h in ((ring, eave),):
        for i in range(len(ringpts)):
            a, b, o = edge_out(ringpts, i)
            face_panel(mesh, a, b, o, g + 2.05, g + 2.3, "dome", 0.1)
            face_panel(mesh, a, b, o, g + 2.3, eave, "pebble", 0.1)
            L = np.linalg.norm(b - a)
            dd = (b - a) / L
            if L > 15:
                n = int(L // 4.2)
                for k in range(n):
                    m = a + dd * (L * (k + 0.5) / n)
                    if np.linalg.norm(m - mid) < 6.0:
                        continue
                    face_panel(mesh, m - dd * 0.65, m + dd * 0.65, o, g + 0.7, g + 1.9, "win", 0.14)
    face_panel(mesh, A, B, out, gb, gb + 2.05, "gymbrick", 0.12)
    face_panel(mesh, mid - d * 1.0, mid + d * 1.0, out, gb, gb + 2.4, "dome", 0.2)
    face_panel(mesh, mid - d * 0.8, mid + d * 0.8, out, gb, gb + 2.3, "win", 0.26)
    face_panel(mesh, mid - d * 0.04, mid + d * 0.04, out, gb, gb + 2.3, "dome", 0.3)
    face_panel(mesh, mid - d * 2.3, mid - d * 1.2, out, g + 0.7, g + 1.9, "win", 0.14)
    face_panel(mesh, mid + d * 1.2, mid + d * 2.3, out, g + 0.7, g + 1.9, "win", 0.14)


def add_pumps(mesh, spec, ground):
    """The gas pump island in the maintenance yard: a raised kerb, two pumps and posts guarding them."""
    a, b = (np.array(p, float) for p in spec["island"])
    d = (b - a) / np.linalg.norm(b - a)
    g = ground_range(ground, [a, b])[1] + 0.3
    add_box(mesh, (*a, g - 0.4), (*b, g - 0.4), 1.9, 0.65, M["gatewalk"])
    for t in (0.3, 0.7):
        m = a + (b - a) * t
        add_box(mesh, (*(m - d * 0.4), g + 0.25), (*(m + d * 0.4), g + 0.25), 0.7, 1.55, M["flagblue"])
        add_box(mesh, (*(m - d * 0.3), g + 1.15), (*(m + d * 0.3), g + 1.15), 0.76, 0.45, M["dome"])
        add_box(mesh, (*(m - d * 0.45), g + 1.8), (*(m + d * 0.45), g + 1.8), 0.82, 0.2, M["dome"])
    for p in (a + d * 0.25, b - d * 0.25):
        add_post(mesh, p[0], p[1], g, g + 1.35, 0.13, M["gold"], 8)


def add_wall(mesh, ground, line, above, thick=0.35, level=None, mat="stone", cap="dome"):
    """A free-standing or retaining wall along a line: it starts in the ground on the lower side and ends
    `above` metres over the higher side (or at `level`)."""
    for a, b in zip(line[:-1], line[1:]):
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        for p0, p1 in zip(*(lambda q: (q[:-1], q[1:]))(along(LineString([a, b]), 3.0))):
            pts = [np.array(p0) + n * s for s in (-1.2, 0, 1.2)] + [np.array(p1) + n * s for s in (-1.2, 0, 1.2)]
            z = ground.at([p[0] for p in pts], [p[1] for p in pts])
            top = level if level is not None else float(np.max(z)) + above
            low = float(np.min(z)) - 0.3
            if top - low > 0.1:
                add_box(mesh, (*p0, low), (*p1, low), thick, top - low, M[mat], top=M[cap])


def add_deck(mesh, spec, ground):
    """The white walled deck beside Jackson Drive, level with the road, with the lower yard to its south,
    the stair booth between them and the walls round the utility building's side entrance."""
    deck = Polygon(spec["outline"])
    add_draped(mesh, deck, ground, 0.55, M["dome"])
    add_wall(mesh, ground, spec["parapet"], 1.35)
    add_draped(mesh, Polygon(spec["yard"]).difference(deck), ground, 0.42, M["gateroad"])
    for line in spec["yard_walls"]:
        add_wall(mesh, ground, line, 1.3, thick=0.3)
    for a, b in zip(spec["rail"][:-1], spec["rail"][1:]):
        g = ground_range(ground, [a, b])[1] + 0.55
        for x, y in along(LineString([a, b]), 0.8):
            add_post(mesh, x, y, g, g + 1.05, 0.05, M["gymtrim"], 6)
        add_box(mesh, (*a, g + 1.0), (*b, g + 1.0), 0.09, 0.09, M["gymtrim"])
    booth = orient(Polygon(spec["booth"]), 1.0)
    ring = list(booth.exterior.coords)[:-1]
    low = ground_range(ground, ring)[0]
    top = ground_range(ground, spec["outline"])[1] + 2.0
    add_block(mesh, booth, low - 0.3, top, 0, wall="dome", roof_mat="gymroof")
    for i in range(len(ring)):
        a, b, out = edge_out(ring, i)
        d = (b - a) / np.linalg.norm(b - a)
        face_panel(mesh, a + d * 0.35, b - d * 0.35, out, top - 1.45, top - 0.35, "win", 0.12)
    add_wall(mesh, ground, spec["stair_wall"], 1.1, thick=0.3, mat="dome")
    add_wall(mesh, ground, spec["side_wall"], 1.2, thick=0.3)


def add_slab(mesh, pts, z, mat):
    for tri in triangles(orient(Polygon(pts), 1.0)):
        tri = list(tri)
        (ax, ay), (bx, by), (cx, cy) = tri
        if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0:
            tri.reverse()
        mesh.tri(*[mesh.vert(x, y, z) for x, y in tri], M[mat])


def add_rail(mesh, pts, zs, mat="stone", h=1.0):
    """Posts and a handrail through points with their own floor heights."""
    for (a, za), (b, zb) in zip(zip(pts[:-1], zs[:-1]), zip(pts[1:], zs[1:])):
        add_box(mesh, (*a, za + h), (*b, zb + h), 0.08, 0.08, M[mat])
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 1.2))
        for k in range(n + 1):
            x, y = np.array(a) + (np.array(b) - np.array(a)) * k / n
            z = za + (zb - za) * k / n
            add_post(mesh, x, y, z - 0.2, z + h, 0.045, M[mat], 6)


def add_young(mesh, spec, ground):
    """The Whitney M. Young, Jr. Statue on its paved half-round, above four walled lawn terraces that step
    down to the drive, with a flight of stairs along each side."""
    L = [[np.array(p, float) for p in line] for line in spec["lines"]]
    gz = lambda p: float(ground.at([p[0]], [p[1]])[0])
    level = [max(gz(a), gz(b), gz((a + b) / 2)) for a, b in L]     # ground at each terrace line, top first
    for i in range(len(L) - 1):
        (a, b), (c, d) = L[i], L[i + 1]
        over = max(gz((a * (1 - s) + b * s) * (1 - t) + (c * (1 - s) + d * s) * t)     # highest ground in the bed
                   for s in np.linspace(0, 1, 9) for t in np.linspace(0, 1, 9))
        top = max(level[i] + 0.15, over + 0.06)
        add_slab(mesh, [a, b, d, c], top, "lawn")
        add_wall(mesh, ground, [c, d], 0.0, thick=0.5, level=top + 0.25, mat="gymtrim")      # retaining wall
        for p, q in ((a, c), (b, d)):
            add_wall(mesh, ground, [p, q], 0.0, thick=0.35, level=top + 0.3, mat="gymtrim")
    add_wall(mesh, ground, [L[0][0], L[0][1]], 0.0, thick=0.35, level=level[0] + 0.45, mat="gymtrim")

    for side in (0, 1):                                            # the two stairs
        pts = [L[i][side] for i in range(len(L))]
        out = L[0][side] - L[0][1 - side]
        out = out / np.linalg.norm(out)
        for i in range(len(L) - 1):
            hi, lo = pts[i] + out * 1.35, pts[i + 1] + out * 1.35
            zh, zl = level[i] + 0.2, level[i + 1] + 0.2
            run = np.linalg.norm(hi - lo)
            d = (hi - lo) / run
            steps = max(3, int((zh - zl) / 0.16) + 1)
            flight = min(run * 0.75, steps * 0.34)
            for k in range(steps):
                p0, p1 = lo + d * flight * k / steps, lo + d * flight * (k + 1) / steps
                across = np.array([-d[1], d[0]])
                under = max(gz(p + across * w) for p in (p0, p1) for w in (-1.1, 0.0, 1.1))
                z = max(zl + (zh - zl) * (k + 1) / steps, under + 0.08)
                low = min(gz(p0), gz(p1)) - 0.3
                add_box(mesh, (*p0, low), (*p1, low), 2.2, z - low, M["gatewalk"], top=M["dome"])
            p0 = lo + d * flight
            low = min(gz(p0), gz(hi)) - 0.3
            across = np.array([-d[1], d[0]])
            under = max(gz(p0 * (1 - t) + hi * t + across * w) for t in np.linspace(0, 1, 6) for w in (-1.1, 0.0, 1.1))
            add_box(mesh, (*p0, low), (*hi, low), 2.2, max(zh, under + 0.08) - low, M["gatewalk"], top=M["gatewalk"])
            for off in (-1.05, 1.05):
                add_rail(mesh, [lo + out * off, p0 + out * off, hi + out * off], [zl, zh, zh])

    c = np.array(spec["statue"], float)
    mid_top = (L[0][0] + L[0][1]) / 2
    face = (L[-1][0] + L[-1][1]) / 2 - mid_top                      # the statue looks down the terraces
    face /= np.linalg.norm(face)
    side = np.array([-face[1], face[0]])
    heading = math.atan2(face[1], face[0])
    court = Point(*c).buffer(3.9, quad_segs=10)
    add_draped(mesh, court, ground, 0.55, M["gatewalk"])
    arc = [c + 3.8 * np.array([math.cos(heading + t), math.sin(heading + t)]) for t in np.linspace(-1.45, 1.45, 13)]
    add_rail(mesh, arc, [gz(p) + 0.55 for p in arc])
    back = [c + 2.3 * np.array([math.cos(heading + t), math.sin(heading + t)]) for t in np.linspace(2.0, 3.3, 9)]
    add_wall(mesh, ground, back, 1.25, thick=0.35, mat="stone")

    g = gz(c) + 0.5
    add_post(mesh, *c, g - 0.3, g + 0.35, 1.25, M["stone"], 20)    # the round plinth
    add_post(mesh, *c, g + 0.35, g + 1.75, 0.72, M["dome"], 20)
    add_post(mesh, *c, g + 1.75, g + 1.9, 0.85, M["stone"], 20)
    g += 1.9                                                       # a standing bronze figure, plainly modelled
    at = lambda f, s, z: (*(c + face * f + side * s), g + z)
    for s in (-0.2, 0.2):
        add_box(mesh, at(-0.08, s, 0), at(0.14, s, 0), 0.24, 1.05, M["bronze"])
    add_box(mesh, at(-0.2, 0, 1.0), at(0.2, 0, 1.0), 0.78, 0.95, M["bronze"])       # coat
    add_box(mesh, at(-0.17, 0, 1.95), at(0.17, 0, 1.95), 0.62, 0.28, M["bronze"])   # shoulders
    add_post(mesh, *at(0, 0, 0)[:2], g + 2.2, g + 2.34, 0.11, M["bronze"], 8)
    add_post(mesh, *at(0.02, 0, 0)[:2], g + 2.32, g + 2.68, 0.2, M["bronze"], 10)
    add_box(mesh, at(0.0, -0.46, 1.15), at(0.12, -0.46, 1.15), 0.18, 0.98, M["bronze"])    # arm at the side
    add_box(mesh, at(0.0, 0.42, 1.9), at(0.55, 0.62, 1.55), 0.18, 0.18, M["bronze"])      # arm held out
    add_box(mesh, at(0.55, 0.62, 1.55), at(0.85, 0.62, 1.72), 0.16, 0.16, M["bronze"])


# --- draped surfaces --------------------------------------------------------------
def add_draped(mesh, geom, ground, lift, mat):
    n = 0
    for p in polys(geom):
        p = shapely.segmentize(p, SEG)
        for tri in triangles(p):
            xs, ys = zip(*tri)
            zs = ground.at(xs, ys) + lift
            mesh.tri(*(mesh.vert(x, y, float(z)) for x, y, z in zip(xs, ys, zs)), mat)
            n += 1
    return n


def add_bridge(mesh, line, width, ground):
    """A flat-sided deck from end to end; height interpolated between the end grounds."""
    za, zb = ground.at([line.coords[0][0], line.coords[-1][0]], [line.coords[0][1], line.coords[-1][1]])
    deck = line.buffer(width / 2, cap_style="flat")
    for p in polys(deck):
        p = shapely.segmentize(p, SEG)
        for tri in triangles(p):
            vs = []
            for x, y in tri:
                s = line.project(Point(x, y), normalized=True)
                vs.append(mesh.vert(x, y, float(za + (zb - za) * s) + 0.8))
            mesh.tri(*vs, M["bridge"])


def add_dashes(mesh, line, ground, dash=3.0, gap=6.0, w=0.15):
    s, L = 0.0, line.length
    while s + dash <= L:
        p, q = line.interpolate(s), line.interpolate(s + dash)
        dx, dy = q.x - p.x, q.y - p.y
        d = math.hypot(dx, dy) or 1
        ox, oy = -dy / d * w / 2, dx / d * w / 2
        zp, zq = ground.at([p.x, q.x], [p.y, q.y]) + LIFT["marking"]
        a = mesh.vert(p.x - ox, p.y - oy, float(zp)); b = mesh.vert(q.x - ox, q.y - oy, float(zq))
        c = mesh.vert(q.x + ox, q.y + oy, float(zq)); e = mesh.vert(p.x + ox, p.y + oy, float(zp))
        mesh.quad(a, b, c, e, M["marking"])
        s += dash + gap


# --- curbs and crosswalks ------------------------------------------------------------
CURB_W, CURB_TOP = 0.15, 0.46     # curb stone width; its top 16 cm above the road (just over the sidewalk)
CROSS_W = 3.0                     # crosswalk width along the road
BAR, BAR_GAP, LINE_W = 0.45, 0.45, 0.2
PAINT_LIFT = 0.33                 # a few cm above the road sheet, like the lane dashes


def quad_facing(mesh, pts, want, mat):
    """A quad from 4 (x, y, z) corners in order around, wound so its normal points along `want`."""
    a, b, c = (np.array(p, float) for p in pts[:3])
    if np.dot(np.cross(b - a, c - a), want) < 0:
        pts = pts[::-1]
    mesh.quad(*(mesh.vert(*map(float, p)) for p in pts), mat)


def add_curbs(mesh, road_poly, edge_skip, ground):
    """Curb stones along the road edges: a face up from the road, a 15 cm top and a face down to the
    ground on the outside (which also closes the gap under the road sheet's edge). `edge_skip` holds
    the places with no curb: the inner-zone cut, parking lots (flush) and curb ramps where paths meet."""
    edge = road_poly.boundary.difference(edge_skip)
    inside = shapely.prepared.prep(road_poly)
    n = 0
    for line in getattr(edge, "geoms", [edge]):
        if line.geom_type != "LineString" or line.length < 0.6:
            continue
        cs = list(shapely.segmentize(line, SEG).coords)
        for (x0, y0), (x1, y1) in zip(cs[:-1], cs[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 0.05:
                continue
            nx, ny = -(y1 - y0) / L, (x1 - x0) / L
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            if inside.contains(Point(mx + nx * 0.3, my + ny * 0.3)):
                nx, ny = -nx, -ny                       # n points away from the road
            g0, g1 = (float(z) for z in ground.at([x0, x1], [y0, y1]))
            o0, o1 = (x0 + nx * CURB_W, y0 + ny * CURB_W), (x1 + nx * CURB_W, y1 + ny * CURB_W)
            go0, go1 = (float(z) for z in ground.at([o0[0], o1[0]], [o0[1], o1[1]]))
            t0, t1 = g0 + CURB_TOP, g1 + CURB_TOP
            quad_facing(mesh, [(x0, y0, g0 + LIFT["asphalt"]), (x1, y1, g1 + LIFT["asphalt"]), (x1, y1, t1), (x0, y0, t0)],
                        (-nx, -ny, 0), M["curb"])
            quad_facing(mesh, [(x0, y0, t0), (x1, y1, t1), (o1[0], o1[1], t1), (o0[0], o0[1], t0)], (0, 0, 1), M["sidewalk"])
            quad_facing(mesh, [(o0[0], o0[1], t0), (o1[0], o1[1], t1), (o1[0], o1[1], min(go1, g1) - 0.05),
                               (o0[0], o0[1], min(go0, g0) - 0.05)], (nx, ny, 0), M["curb"])
            n += 6
    return n


def crossing_styles():
    """OSM crossing ways -> paint style: zebra (bars), ladder (bars + edge lines), lines (edge lines only).
    Unmarked crossings get none; marked ones without a style get zebra bars, the common US look."""
    out = {}
    for e in json.loads((DATA / "raw" / "osm_full.json").read_text(encoding="utf-8"))["elements"]:
        t = e.get("tags", {})
        if e["type"] != "way" or t.get("footway") != "crossing":
            continue
        kind, marks = t.get("crossing", ""), t.get("crossing:markings", "")
        if kind == "unmarked" or marks == "no":
            continue
        style = "ladder" if marks.startswith("ladder") else "lines" if marks == "lines" else "zebra"
        out[f"w{e['id']}"] = style
    return out


def _flat_rect(mesh, cx, cy, ux, uy, half_u, half_v, ground, mat):
    """A painted rectangle on the road: centre, unit direction u, half sizes along u and across it."""
    vx, vy = -uy, ux
    pts = [(cx + sa * ux * half_u + sb * vx * half_v, cy + sa * uy * half_u + sb * vy * half_v)
           for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    zs = ground.at([p[0] for p in pts], [p[1] for p in pts]) + PAINT_LIFT
    quad_facing(mesh, [(x, y, float(z)) for (x, y), z in zip(pts, zs)], (0, 0, 1), mat)


def add_crosswalk(mesh, line, style, road_core, ground):
    """Paint across the road where the crossing way runs over it (road_core = the road shrunk a little,
    so the paint stops short of the curb)."""
    n = 0
    part = line.intersection(road_core)
    for seg in getattr(part, "geoms", [part]):
        if seg.geom_type != "LineString" or seg.length < 2.0:
            continue
        (ax, ay), (bx, by) = seg.coords[0], seg.coords[-1]
        L = math.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / L, (by - ay) / L          # along the walk
        if style in ("zebra", "ladder"):
            k = int((L + BAR_GAP) // (BAR + BAR_GAP))
            start = (L - (k * BAR + (k - 1) * BAR_GAP)) / 2 + BAR / 2
            for i in range(k):
                s = start + i * (BAR + BAR_GAP)
                # bars run with the traffic: long across the walk direction
                _flat_rect(mesh, ax + ux * s, ay + uy * s, ux, uy, BAR / 2, CROSS_W / 2 - (0.25 if style == "ladder" else 0), ground, M["paint"])
                n += 2
        if style in ("ladder", "lines"):
            vx, vy = -uy, ux
            for side in (-1, 1):
                off = side * (CROSS_W / 2 - LINE_W / 2)
                pieces = max(1, int(L // 2.0))           # short pieces, so the paint follows the ground
                for i in range(pieces):
                    s = (i + 0.5) * L / pieces
                    _flat_rect(mesh, ax + ux * s + vx * off, ay + uy * s + vy * off, ux, uy, L / pieces / 2, LINE_W / 2, ground, M["paint"])
                    n += 2
    return n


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
    z0 = float(round(ground.z_anchor))
    R = cfg["inner_zone_radius_m"]
    inner_disc = Point(0, 0).buffer(R, quad_segs=64)
    out = MESH / tag
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.npz"):
        old.unlink()

    # --- buildings ------------------------------------------------------------------
    blds = load(tag, "buildings")
    table, fails = [], []
    inner_mesh, tiles, marks = Mesh(), defaultdict(Mesh), Mesh()
    n_windows, roofs, domes = 0, {"flat": 0, "hip": 0, "hip_failed": 0, "lidar": 0}, []
    lidar = Lidar(tag)
    field_src = RoofField(tag, ground) if lidar.ok else None
    if field_src:
        print(f"lidar roofs: KY lidar ground sits {field_src.offset:+.2f} m from the 3DEP terrain (corrected)")
    # where each building's entrance faces: the nearest path or street in the inner zone
    walk_lines = [g for g, p in load(tag, "paths") + load(tag, "roads")
                  if g.intersects(inner_disc) and p.get("tunnel") in (None, "no") and g.geom_type.endswith("LineString")]
    walk_tree = shapely.STRtree(walk_lines)

    def nearest_walk(poly):
        c = poly.centroid
        i = walk_tree.nearest(c)
        if i is None:
            return None
        q = shapely.ops.nearest_points(walk_lines[i], c)[0]
        return (q.x, q.y)

    specs = load_specs()
    low_wings = {w["osm_id"]: w for w in specs.get("_extras", {}).get("low_wings", [])}
    n_spec = 0
    for bid, (g, p) in enumerate(blds):
        spec = specs.get(p.get("name") or "") or specs.get(p["osm_id"])
        table.append({k: p.get(k) for k in ("osm_id", "name", "building", "on_campus", "inner", "landmark",
                                             "height", "height_source", "footprint_source")}
                     | {"seed": zlib.crc32(p["osm_id"].encode()) & 0xFFFF}
                     | ({"wall_mat": spec["wall"], "wall_rgb": spec.get("color")} if spec else {}))
        n_spec += bool(spec)
        hand = specs.get("_extras", {})
        if p["osm_id"] == hand.get("exum", {}).get("osm_id"):
            add_exum(inner_mesh, hand["exum"], ground, bid)
            continue
        by_hand = {hand.get(k, {}).get("osm_id"): (hand.get(k), f) for k, f in
                   (("utility", add_utility), ("warehouse", add_warehouse), ("coop", add_coop), ("khall", add_khall), ("atwood", add_atwood), ("hunter", add_hunter), ("jackson", add_jackson), ("blazer", add_blazer), ("combs", add_combs), ("mccullin", add_mccullin), ("carver", add_carver),
                    ("chandler", add_chandler), ("hume", add_hume), ("annexac", add_annexac), ("bell", add_bell),
                    ("betty", add_betty), ("hill", add_hill),
                    ("hathaway", add_hathaway), ("bradford", add_bradford), ("shauntee", add_shauntee), ("asb", add_asb), ("wood", add_wood),
                    ("younghall", add_younghall), ("thorobred", add_thorobred), ("halls", add_halls), ("jones", add_jones),
                    ("tunnels", add_tunnels), ("president", add_president), ("aqualab", add_aqualab), ("fieldhouse", add_fieldhouse), ("grandstand", add_grandstand), ("redbarn", add_redbarn), ("motorpool", add_motorpool), ("chappell", add_chappell))}
        if p["osm_id"] in hand.get("tunnels", {}).get("skip", []):
            continue                              # built with the first hoop house
        if p["osm_id"] in by_hand:
            spec_, build = by_hand[p["osm_id"]]
            spec_ = {**spec_, "footprint": list(g.exterior.coords)[:-1]}
            build(inner_mesh, spec_, ground, bid)
            continue
        if p["osm_id"] == hand.get("booth", {}).get("osm_id"):
            add_booth(inner_mesh, hand["booth"], ground, bid)
            continue
        wall_mat = "glass" if spec and spec.get("wall") == "glass" else "wall"
        base, roof = p["base_z"], p["roof_z"]
        gmean = (p["ground_min"] + p["ground_max"]) / 2
        if p.get("landmark"):
            # stone body, no windows, dome where the lidar peaks (wherever the landmark is)
            area = add_block(marks, g, base, roof, bid, wall="stone", roof_mat="stone")
            d = dome_from_lidar(lidar, g, p["height"]) if lidar.ok else None
            if d:
                px, py, r, top = d
                parts = add_dome(marks, px, py, r, roof, gmean + top, M, bid)
                domes.append(f"{p['name']}: r {r:.1f} m, top {top:.1f} m above ground")
        elif (p["inner"] and p.get("on_campus") and field_src is not None
              and p.get("height_source") != "hand_checked"       # built since the lidar flight
              and (f := field_src.field(g))):
            # KSU buildings: walls and roof straight from the lidar surface (lidar_roofs.py)
            area, top_fn = add_lidar_building(inner_mesh, g, base, p["ground_max"], f, M, bid, wall=wall_mat)
            n_windows += add_windows(inner_mesh, g, roof, p, ground, bid, top_fn, seed=table[-1]["seed"],
                                     door_toward=nearest_walk(g), spec=spec)
            roofs["lidar"] += 1
            if abs(area - g.area) > 0.03 * g.area + 0.5:
                fails.append(f"{p['osm_id']}: lidar roof area {area:.1f} != footprint {g.area:.1f}")
            continue
        elif p["osm_id"] in low_wings:
            # one footprint, two heights: cut the low wings out of the tall block
            w = low_wings[p["osm_id"]]
            lows = unary_union([Polygon(a) for a in w["areas"]]).intersection(g)
            parts = [(q, roof) for q in getattr(g.difference(lows), "geoms", [g.difference(lows)])]
            for q in getattr(lows, "geoms", [lows]):
                xy = np.array(q.exterior.coords)
                parts.append((q, float(ground.at(xy[:, 0], xy[:, 1]).max()) + w["height_m"]))
            area = 0.0
            for q, top in parts:
                if q.area < 2:
                    continue
                q = orient(q, 1.0)
                area += add_block(inner_mesh, q, base, top, bid, wall=wall_mat)
                n_windows += add_windows(inner_mesh, q, top, p, ground, bid, seed=table[-1]["seed"],
                                         door_toward=nearest_walk(q), spec=spec)
            roofs["flat"] += 1
        elif p["inner"]:
            shape_ = roof_shape(p, roof, p["ground_max"], gmean)
            if shape_[0] == "hip":
                eave, rise = shape_[1], shape_[2]
                hip = Mesh()
                area = add_hip_roof(hip, g, eave, rise, M["roof"], bid)
                if abs(area - g.area) <= 0.03 * g.area + 0.5:
                    add_block(inner_mesh, g, base, eave, bid, flat=False)
                    inner_mesh.extend(hip)
                    roof = eave
                    roofs["hip"] += 1
                else:  # odd outline the roof sampler can't close: fall back to flat
                    area = add_block(inner_mesh, g, base, roof, bid)
                    roofs["hip_failed"] += 1
            else:
                area = add_block(inner_mesh, g, base, roof, bid, wall=wall_mat)
                roofs["flat"] += 1
            flat_top = not (shape_[0] == "hip" and roof == shape_[1])  # pitched roofs get eaves, not coping
            n_windows += add_windows(inner_mesh, g, roof, p, ground, bid, seed=table[-1]["seed"],
                                     door_toward=nearest_walk(g), coping=flat_top, spec=spec)
        else:
            c = g.centroid
            area = add_block(tiles[(math.floor(c.x / TILE), math.floor(c.y / TILE))], g, base, roof, bid)
        if abs(area - g.area) > 0.01 * g.area + 0.5:
            fails.append(f"{p['osm_id']}: roof area {area:.1f} != footprint {g.area:.1f} (roof not closed)")

    # --- things seen in the reference footage that the map data lacks ------------------
    extras = specs.get("_extras", {})
    by_id = {p["osm_id"]: (i, p) for i, (_, p) in enumerate(blds)}
    for r in extras.get("pitched_roofs", []):
        bid, p = by_id[r["osm_id"]]
        add_ridge_roof(inner_mesh, r["eave"], r["ridge"], p["roof_z"] + 0.05, r["rise_m"], bid)
    if (st := extras.get("smokestack")):
        table.append({"osm_id": "smokestack", "name": st["name"], "building": "chimney", "on_campus": True,
                      "inner": True, "landmark": False, "height": st["height_m"], "height_source": "lidar",
                      "footprint_source": "reference footage", "seed": 0, "wall_mat": "brick", "wall_rgb": st["color"]})
        add_stack(inner_mesh, *st["xy"], st["height_m"], st["radius_base_m"], st["radius_top_m"], ground, len(table) - 1)
    n_fb = 0
    mine = []
    if (sw := extras.get("skywalk")):
        paths = load(tag, "paths")
        mine = sw["walks"] + ["w817727242"]        # built by the skywalk, not as separate footbridge pieces
        add_skywalk(inner_mesh, sw, paths, blds, [g for g, p in load(tag, "roads") if p.get("tunnel") in (None, "no")], ground)
    if (ct := extras.get("crosswalk_tunnel")):
        add_crosswalk_tunnel(inner_mesh, ct, ground)
    if (gate := extras.get("gate")):
        add_gate(inner_mesh, gate, ground)
    if (qc := extras.get("quattro")):
        add_quattro(inner_mesh, qc, ground)
    if (bp := extras.get("ballpark")):
        add_ballpark(inner_mesh, bp, ground)
    if (sc := extras.get("stableclub")):
        add_stableclub(inner_mesh, sc, ground)
    if (aqs := extras.get("aquasite")):
        add_aquasite(inner_mesh, aqs, ground)
    if (sh := extras.get("spring")):
        add_springhouse(inner_mesh, sh, ground)
    if (am := extras.get("amph")):
        add_amphitheater(inner_mesh, am, ground)
    if (yg := extras.get("young")):
        add_young(inner_mesh, yg, ground)
    if (dk := extras.get("deck")):
        add_deck(inner_mesh, dk, ground)
    if (pm := extras.get("pumps")):
        add_pumps(inner_mesh, pm, ground)
    if (fb := extras.get("footbridges")):
        for g, p in load(tag, "paths"):
            if (p.get("bridge") not in (None, "no") and p["osm_id"] not in mine and g.intersects(inner_disc)
                    and g.geom_type == "LineString"):
                add_footbridge(inner_mesh, g, ground, fb["deck_above_ground_m"], fb["width_m"], fb["height_m"])
                n_fb += 1
    print(f"reference footage: {n_spec} buildings described, smokestack {'added' if extras.get('smokestack') else 'no'}, "
          f"{n_fb} footbridge pieces")

    # --- inner streets ----------------------------------------------------------------
    roads = [(g, p) for g, p in load(tag, "roads") if p.get("tunnel") in (None, "no")]
    surf, walk, bridges, marked = [], [], [], []
    for g, p in roads:
        w = ROAD_W.get(p["highway"], 6)
        if p.get("bridge") not in (None, "no"):
            bridges.append((g, w))
            continue
        if not g.intersects(inner_disc):
            continue
        surf.append(g.buffer(w / 2, quad_segs=4))
        if p["highway"] in SIDEWALK_ROADS:
            walk.append(g.buffer(w / 2 + SIDEWALK_W, quad_segs=4))
        if p["highway"] in MARKED_ROADS:
            marked.append(g)
    footprints = unary_union([g for g, p in blds if p["inner"]])
    road_poly = unary_union(surf).intersection(inner_disc)
    walk_poly = unary_union(walk).difference(road_poly).difference(footprints).intersection(inner_disc)
    paths = [g.buffer(PATH_W.get(p["highway"], 2.0) / 2, quad_segs=3) for g, p in load(tag, "paths")
             if g.intersects(inner_disc) and p.get("tunnel") in (None, "no") and p.get("bridge") in (None, "no")]
    path_poly = (unary_union(paths).difference(road_poly).difference(walk_poly).difference(footprints)
                 .intersection(inner_disc)) if paths else None

    streets = Mesh()
    n_road = add_draped(streets, road_poly, ground, LIFT["asphalt"], M["asphalt"])
    n_walk = add_draped(streets, walk_poly, ground, LIFT["sidewalk"], M["sidewalk"])
    n_path = add_draped(streets, path_poly, ground, LIFT["path"], M["path"])
    for g in marked:
        for part in getattr(g.intersection(inner_disc), "geoms", [g.intersection(inner_disc)]):
            if part.geom_type == "LineString" and part.length > 10:
                add_dashes(streets, part, ground)
    # curbs: along every inner road edge except the zone cut, parking lots (flush) and curb ramps
    all_paths = [(g, p) for g, p in load(tag, "paths") if g.intersects(inner_disc)]
    ramps = unary_union([g.intersection(road_poly.boundary) for g, _ in all_paths]).buffer(1.6)
    parking = unary_union([g for g, _ in load(tag, "parking")]).buffer(1.5)
    skip = unary_union([inner_disc.exterior.buffer(0.5), parking, ramps])
    n_curb = add_curbs(streets, road_poly, skip, ground)
    styles = crossing_styles()
    road_core = road_poly.buffer(-0.4)
    n_cross, n_cross_tris = 0, 0
    for g, p in all_paths:
        if p["osm_id"] in styles:
            t = add_crosswalk(streets, g, styles[p["osm_id"]], road_core, ground)
            n_cross += t > 0
            n_cross_tris += t
    bridge_mesh = Mesh()
    for g, w in bridges:
        add_bridge(bridge_mesh, g, w, ground)

    # --- save -------------------------------------------------------------------------
    files = {}
    files["inner_buildings"] = inner_mesh.save(out / "inner_buildings.npz", z0)
    files["landmarks"] = marks.save(out / "landmarks.npz", z0)
    files["inner_streets"] = streets.save(out / "inner_streets.npz", z0)
    files["bridges"] = bridge_mesh.save(out / "bridges.npz", z0)
    for (i, j), m in sorted(tiles.items()):
        files[f"outer_{i}_{j}"] = m.save(out / f"outer_{i}_{j}.npz", z0)
    (out / "buildings_table.json").write_text(json.dumps(table), encoding="utf-8")
    manifest = {"z0": z0, "materials": MATERIALS, "tile_m": TILE, "inner_radius_m": R,
                "files": files, "dem": f"data/dem/dem_{tag}.npy"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    # --- tests ------------------------------------------------------------------------
    for name in files:
        d = np.load(out / f"{name}.npz")
        v, t, mat = d["verts"], d["tris"], d["mat"]
        if t.max() >= len(v) or t.min() < 0:
            fails.append(f"{name}: bad vertex index")
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        nrm = np.cross(b - a, c - a)
        flat = np.isin(mat, [M["roof"], M["asphalt"], M["sidewalk"], M["path"], M["marking"], M["bridge"], M["paint"]])
        down = int((nrm[flat, 2] <= 0).sum())
        if down:
            fails.append(f"{name}: {down} roof/ground triangles face down")
        if not np.isfinite(v).all():
            fails.append(f"{name}: non-finite vertices")

    tri_inner = files["inner_buildings"] + files["inner_streets"]
    tri_outer = sum(v for k, v in files.items() if k.startswith("outer_"))
    print(f"z0 = {z0} m (anchor ground {ground.z_anchor:.2f})")
    print(f"lidar roofs as clean planes: {getattr(add_lidar_building, 'planar', 0)}, height-field fallback: "
          f"{getattr(add_lidar_building, 'fallback', 0)}")
    print(f"roofs (inner): {roofs}; landmarks: {len(domes)} domes -> " + "; ".join(domes))
    print(f"inner zone: {sum(p['inner'] for _, p in blds)} buildings, {n_windows:,} windows, "
          f"{files['inner_buildings']:,} building tris")
    print(f"  streets: road {n_road:,} tris ({road_poly.area/1e4:.1f} ha), sidewalk {n_walk:,} "
          f"({walk_poly.area/1e4:.1f} ha), paths {n_path:,}, total {files['inner_streets']:,} tris")
    print(f"  curbs {n_curb:,} tris; crosswalks painted {n_cross} of {sum(1 for g, p in all_paths if p['osm_id'] in styles)} "
          f"marked ({n_cross_tris:,} tris)")
    print(f"outer: {sum(not p['inner'] for _, p in blds)} buildings in {len(tiles)} tiles, {tri_outer:,} tris")
    print(f"bridges: {len(bridges)} decks, {files['bridges']:,} tris")
    print(f"total: {tri_inner + tri_outer + files['bridges']:,} triangles -> {out}")
    if fails:
        raise SystemExit(f"FAILED {len(fails)} checks, e.g. {fails[:5]}")
    print("all geometry checks passed")


if __name__ == "__main__":
    main()
