"""Detailed campus buildings: roofs taken straight from the lidar surface.

Stage 9's percentile rule guesses one roof per building (hip or flat). Campus buildings are
often several things at once: Atwood is a flat membrane wing with rooftop units next to a
shingled pitched roof with dormers; Hunter Hall is a flat slab with a lower annex. So for
KSU buildings the roof IS the lidar first-return surface (1 m), cleaned up:
  * a 3x3 median removes speckle; pixels much higher than the roof and green in the summer
    photo (overhanging trees) are replaced by the roof's median
  * heights are absolute (DSM), shifted onto the 3DEP terrain the scene uses, so roofs stay
    level on sloping ground instead of tilting with it
Walls go up to the roof edge height measured along the outline (every metre), so gable ends,
lower wings and annexes get their own wall heights. Everything stays closed: the roof is a
height field over the footprint, and its outline points are the wall tops.
"""
import json
import math

import numpy as np
import shapely
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from shapely.geometry import MultiPoint

from common import DATA

Image.MAX_IMAGE_PIXELS = None
STEP = 1.0       # roof sample spacing (m), = lidar resolution
TREE_JUMP = 3.0  # a pixel this far above the roof's 75th percentile and green = tree, not roof


class RoofField:
    def __init__(self, tag, ground):
        d = DATA / "lidar"
        m = json.loads((d / f"{tag}_dsm.json").read_text())
        self.dsm = np.load(d / f"{tag}_dsm.npy")
        dtm = np.load(d / f"{tag}_dtm.npy")
        self.dtm = dtm
        self.x0, self.y1 = m["x_min"], m["y_max"]
        # vertical offset between Kentucky's lidar ground and the 3DEP terrain in the scene
        H, W = dtm.shape
        rr, cc = np.meshgrid(np.arange(50, H - 50, 97), np.arange(50, W - 50, 97), indexing="ij")
        xs, ys = self.x0 + 0.5 + cc.ravel(), self.y1 - 0.5 - rr.ravel()
        self.offset = float(np.nanmedian(dtm[rr.ravel(), cc.ravel()] - ground.at(xs, ys)))
        meta = json.loads((DATA / "imagery" / "sharp.json").read_text())
        self.photo = np.asarray(Image.open(DATA / "imagery" / "sharp.jpg"))
        self.pm = meta

    def green(self, x, y):
        m = self.pm
        c = np.clip(((x - m["x_min"]) / m["res"]).astype(int), 0, self.photo.shape[1] - 1)
        r = np.clip(((m["y_min"] + m["size"] - y) / m["res"]).astype(int), 0, self.photo.shape[0] - 1)
        rgb = self.photo[r, c].astype(np.float32) / 255
        return (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) > 0.03

    def field(self, poly):
        """Cleaned absolute roof heights on a 1 m grid covering poly (+3 m), with values outside
        the footprint filled from the nearest roof pixel so sampling at the outline is safe."""
        minx, miny, maxx, maxy = poly.buffer(3).bounds
        c0, c1 = int(math.floor(minx - self.x0)), int(math.ceil(maxx - self.x0))
        r0, r1 = int(math.floor(self.y1 - maxy)), int(math.ceil(self.y1 - miny))
        z = self.dsm[r0:r1, c0:c1].astype(np.float32) - self.offset
        X, Y = np.meshgrid(self.x0 + 0.5 + np.arange(c0, c1), self.y1 - 0.5 - np.arange(r0, r1))
        inside = shapely.contains_xy(poly.buffer(-0.5), X, Y)
        # map outlines and lidar can disagree by a metre or two: slide the lidar window up to
        # +-2 px to where most of the footprint is "something standing" (> 2.5 m above ground)
        Hd, Wd = self.dsm.shape
        best, sx, sy = -1.0, 0, 0
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                a0, a1, b0, b1 = r0 + dy, r1 + dy, c0 + dx, c1 + dx
                if a0 < 0 or b0 < 0 or a1 > Hd or b1 > Wd:
                    continue
                hi = (self.dsm[a0:a1, b0:b1] - self.dtm[a0:a1, b0:b1]) > 2.5
                s = hi[inside].mean() - 0.002 * (dx * dx + dy * dy)  # prefer no shift on ties
                if s > best:
                    best, sx, sy = s, dx, dy
        z = self.dsm[r0 + sy:r1 + sy, c0 + sx:c1 + sx].astype(np.float32) - self.offset
        nd = self.dsm[r0 + sy:r1 + sy, c0 + sx:c1 + sx] - self.dtm[r0 + sy:r1 + sy, c0 + sx:c1 + sx]
        # pixels barely above the ground are not roof (outline overhanging a lawn, a covered gap)
        inside_roof = inside & (nd > 1.5)
        if inside_roof.sum() >= 6:
            inside = inside_roof
        if inside.sum() < 6:
            inside = shapely.contains_xy(poly, X, Y)
        if inside.sum() < 6:
            return None
        v = z[inside]
        p50, p75 = np.median(v), np.percentile(v, 75)
        tree = inside & (z > p75 + TREE_JUMP) & self.green(X, Y)
        z = np.where(tree, p50, z)
        import warnings
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        pad = np.pad(np.where(inside, z, np.nan), 1, mode="edge")
        med = np.nanmedian(sliding_window_view(pad, (3, 3)), axis=(-2, -1))
        z = np.where(inside, np.where(np.isnan(med), z, med), np.nan)
        # edge pixels straddle wall and ground (1 m lidar), which makes eaves sag: drop the outer
        # ring and let the fill below carry the roof out to the wall
        core = inside & shapely.contains_xy(poly.buffer(-1.3), X, Y)
        if core.sum() >= 6:
            z = np.where(core, z, np.nan)
        z, n_planes = planarize(z)
        # fill outside by repeatedly taking the mean of valid neighbours (nearest-ish)
        for _ in range(12):
            if not np.isnan(z).any():
                break
            p = np.pad(z, 1, mode="edge")
            nb = sliding_window_view(p, (3, 3))
            fill = np.nanmean(nb, axis=(-2, -1))
            z = np.where(np.isnan(z), fill, z)
        z = np.where(np.isnan(z), p50, z)
        last = getattr(planarize, "last", None) or {}
        return {"z": z, "x0": self.x0 + c0, "y1": self.y1 - r0, "p50": float(p50), "shift": (sx, sy),
                "roof_share": float(best), "planes": n_planes,
                "labels": last.get("labels"), "plane_coef": last.get("planes")}

    @staticmethod
    def sample(f, x, y):
        """Bilinear sample of a field at local points (pixel centers at +0.5)."""
        z = f["z"]
        H, W = z.shape
        fx = np.clip(np.asarray(x) - f["x0"] - 0.5, 0, W - 1.001)
        fy = np.clip(f["y1"] - np.asarray(y) - 0.5, 0, H - 1.001)
        c, r = fx.astype(int), fy.astype(int)
        dx, dy = fx - c, fy - r
        return ((z[r, c] * (1 - dx) + z[r, c + 1] * dx) * (1 - dy) + (z[r + 1, c] * (1 - dx) + z[r + 1, c + 1] * dx) * dy)


FLAT_GRAD = 0.22   # rise per metre below which a pixel counts as part of a flat roof
LEVEL_TOL = 0.45   # neighbours within this height join the same flat level


def terrace(z):
    """Flat roofs come out of the lidar slightly wavy. Grow regions of near-flat pixels whose
    neighbours differ by < LEVEL_TOL, and set each region (>= 6 px) to its median: real flat
    roofs become flat, and different levels (wings, annexes, penthouses) keep their own height.
    Sloped pixels (pitched roofs) are left as measured."""
    from collections import deque
    H, W = z.shape
    gy, gx = np.gradient(np.where(np.isnan(z), np.nanmedian(z), z))
    flat = ~np.isnan(z) & (np.hypot(gx, gy) < FLAT_GRAD)
    label = np.full(z.shape, -1, np.int32)
    out = z.copy()
    n = 0
    for r0, c0 in zip(*np.nonzero(flat)):
        if label[r0, c0] >= 0:
            continue
        q, members = deque([(r0, c0)]), []
        label[r0, c0] = n
        while q:
            r, c = q.popleft()
            members.append((r, c))
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < H and 0 <= cc < W and flat[rr, cc] and label[rr, cc] < 0 \
                        and abs(z[rr, cc] - z[r, c]) < LEVEL_TOL:
                    label[rr, cc] = n
                    q.append((rr, cc))
        if len(members) >= 6:
            rs, cs = zip(*members)
            out[rs, cs] = np.median(z[rs, cs])
        n += 1
    return out


PLANE_TOL = 0.30     # a pixel joins a roof plane if it's within this of the plane (m)
PLANE_MIN = 8        # planes smaller than this (px = m^2) are merged into a neighbour
FLAT_SLOPE = 0.07    # planes flatter than this (rise per metre, ~4 deg) are made exactly level
EXTEND = 3           # pixels: how far planes carry on past the measured roof (eaves, the dropped rim)


def _fit(rs, cs, z):
    """Least-squares plane z = a*c + b*r + d over pixels (rs, cs)."""
    A = np.column_stack([cs, rs, np.ones(len(rs))]).astype(np.float64)
    sol, *_ = np.linalg.lstsq(A, z[rs, cs].astype(np.float64), rcond=None)
    return sol


def planarize(z):
    """Roof surfaces as planes instead of raw lidar bumps.

    Region growing on the 1 m roof grid: seeds are the pixels whose 3x3 neighbourhood is most
    planar; a region takes in neighbours within PLANE_TOL of its plane, refitting as it grows. Each
    region becomes its plane (flat ones exactly level at their median, so wings and penthouses keep
    their own heights; pitched ones keep their measured slope as a clean plane). Small leftovers go
    to the neighbouring plane that fits them best. Finally the planes are carried EXTEND px past the
    measured roof, so eaves keep the roof's slope instead of sagging into an averaged rim.
    Returns (heights with NaN where nothing reached, number of planes)."""
    from collections import deque
    planarize.last = None
    H, W = z.shape
    valid = ~np.isnan(z)
    if valid.sum() < 6:
        return z, 0
    zf = np.where(valid, z, np.nanmedian(z))
    # planarity of each pixel's 3x3 window: residual of a plane fit (via second differences)
    rough = np.abs(np.gradient(np.gradient(zf, axis=0), axis=0)) + np.abs(np.gradient(np.gradient(zf, axis=1), axis=1))
    order = np.argsort(np.where(valid, rough, np.inf), axis=None)
    label = np.full((H, W), -1, np.int32)
    planes = []
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for idx in order:
        r0, c0 = divmod(int(idx), W)
        if not valid[r0, c0]:
            break
        if label[r0, c0] >= 0:
            continue
        # seed plane from the free valid pixels of the 3x3 window
        rr, cc = np.mgrid[max(r0 - 1, 0):min(r0 + 2, H), max(c0 - 1, 0):min(c0 + 2, W)]
        m = valid[rr, cc] & (label[rr, cc] < 0)
        if m.sum() < 4:
            continue
        p = _fit(rr[m], cc[m], z)
        k = len(planes)
        members = [(r0, c0)]; label[r0, c0] = k
        q = deque([(r0, c0)])
        next_refit = 16
        while q:
            r, c = q.popleft()
            for dr, dc in nbrs:
                a, b = r + dr, c + dc
                if 0 <= a < H and 0 <= b < W and valid[a, b] and label[a, b] < 0 \
                        and abs(z[a, b] - (p[0] * b + p[1] * a + p[2])) < PLANE_TOL:
                    label[a, b] = k; members.append((a, b)); q.append((a, b))
                    if len(members) >= next_refit:   # refit as the region grows
                        ms = np.array(members); p = _fit(ms[:, 0], ms[:, 1], z); next_refit *= 2
        ms = np.array(members)
        p = _fit(ms[:, 0], ms[:, 1], z)
        planes.append({"p": p, "n": len(members), "rows": ms[:, 0], "cols": ms[:, 1]})
    # small regions: give their pixels to the neighbouring big plane that fits them best
    big = np.array([pl["n"] >= PLANE_MIN for pl in planes])
    for k, pl in enumerate(planes):
        if big[k]:
            continue
        for r, c in zip(pl["rows"], pl["cols"]):
            best, err = -1, 1e9
            for dr in (-2, -1, 0, 1, 2):
                for dc in (-2, -1, 0, 1, 2):
                    a, b = r + dr, c + dc
                    if 0 <= a < H and 0 <= b < W and label[a, b] >= 0 and big[label[a, b]]:
                        pp = planes[label[a, b]]["p"]
                        e = abs(z[r, c] - (pp[0] * c + pp[1] * r + pp[2]))
                        if e < err:
                            best, err = label[a, b], e
            label[r, c] = best if best >= 0 else label[r, c]
    # flat planes: exactly level at the median of their pixels
    for k, pl in enumerate(planes):
        if big[k] and math.hypot(pl["p"][0], pl["p"][1]) < FLAT_SLOPE:
            mask = label == k
            pl["p"] = np.array([0.0, 0.0, float(np.median(z[mask]))]) if mask.any() else pl["p"]
    # only planes that kept pixels count
    keep = np.zeros(len(planes), bool)
    keep[np.unique(label[label >= 0])] = True
    label = np.where((label >= 0) & keep[np.maximum(label, 0)], label, -1)
    # carry planes past the measured roof: nearest label spreads outward (EXTEND px for the field;
    # the label grid keeps spreading until the whole window is covered, for the plane polygons)
    def spread(lab):
        grow = lab.copy()
        for dr, dc in nbrs:
            sh = np.full_like(lab, -1)
            sh[max(dr, 0):H + min(dr, 0), max(dc, 0):W + min(dc, 0)] = lab[max(-dr, 0):H + min(-dr, 0), max(-dc, 0):W + min(-dc, 0)]
            grow = np.where((grow < 0) & (sh >= 0), sh, grow)
        return grow
    for _ in range(EXTEND):
        label = spread(label)
    full = label.copy()
    for _ in range(H + W):
        if (full >= 0).all() or not (full >= 0).any():
            break
        full = spread(full)
    out = np.full((H, W), np.nan, np.float32)
    R, C = np.mgrid[0:H, 0:W]
    for k, pl in enumerate(planes):
        mask = label == k
        if mask.any():
            out[mask] = pl["p"][0] * C[mask] + pl["p"][1] * R[mask] + pl["p"][2]
    # anything left unlabelled (isolated small bits) keeps its cleaned lidar height
    out = np.where(np.isnan(out) & valid, z, out)
    planarize.last = {"labels": full, "planes": [pl["p"] for pl in planes]}
    return out, int(keep.sum())


SIMPLIFY_M = 1.2   # plane outlines: staircase pixel edges straightened to within this
STEP_MIN = 0.6     # planes meeting within this height join seamlessly (ridge, hip); more = a step


def plane_polygons(poly, f):
    """The roof as polygons, one per fitted plane, covering the footprint exactly.
    Pixel regions of the label grid are traced, their shared edges simplified together (so they
    still meet without gaps), then clipped to the footprint. Returns [(polygon, plane fn)] or None."""
    lab, coef = f.get("labels"), f.get("plane_coef")
    if lab is None or not coef or (lab < 0).any():
        return None
    H, W = lab.shape
    x0, y1 = f["x0"], f["y1"]
    polys, fns = [], []
    for k in np.unique(lab):
        rs, cs = np.nonzero(lab == k)
        boxes = shapely.box(x0 + cs, y1 - rs - 1, x0 + cs + 1, y1 - rs)
        polys.append(shapely.union_all(boxes))
        a, b, d = coef[k]
        # plane in pixel coords (c, r) -> local x, y: c = x - x0 - 0.5, r = y1 - y - 0.5
        fns.append(lambda x, y, a=a, b=b, d=d: a * (np.asarray(x) - x0 - 0.5) + b * (y1 - np.asarray(y) - 0.5) + d)
    simp = shapely.coverage_simplify(np.array(polys, dtype=object), SIMPLIFY_M, simplify_boundary=False)
    out = []
    for g, fn in zip(simp, fns):
        c = shapely.intersection(shapely.make_valid(g), poly)
        parts = [p for p in getattr(c, "geoms", [c]) if p.geom_type == "Polygon" and p.area > 0.05]
        out += [(p, fn) for p in parts]
    total = sum(p.area for p, _ in out)
    if abs(total - poly.area) > 0.03 * poly.area + 0.5:   # simplification broke the coverage: give up
        return None
    return out


def add_planar_building(mesh, poly, base, ground_max, f, M, bid, wall="wall"):
    """Walls + a roof of clean plane polygons (see plane_polygons): crisp ridges, hips and level
    changes, with vertical steps where neighbouring planes sit at different heights. Returns
    (roof area, wall-top function) like add_lidar_building, or None if the planes don't fit."""
    from shapely.geometry import Point
    pieces = plane_polygons(poly, f)
    if not pieces:
        return None
    floor_z = ground_max + 2.4
    zf = lambda fn, x, y: float(max(float(fn(x, y)), floor_z))
    tree = shapely.STRtree([p for p, _ in pieces])

    def plane_at(x, y, probe):
        """Index of the plane covering (x, y), found from a probe point just inside the outline."""
        idx = tree.query(Point(*probe), predicate="intersects")
        if len(idx) == 0:
            idx = [tree.nearest(Point(*probe))]
        return int(idx[0])

    # where planes meet (ridges, hips, valleys) their traced edge only approximates the true
    # intersection, so their heights there differ a little: at a shared corner, planes within
    # STEP_MIN of each other all take the highest value and join seamlessly; bigger differences
    # are real steps (a wing, a penthouse) and get a vertical face
    owners = {}
    for i, (p, _) in enumerate(pieces):
        for ring in [p.exterior, *p.interiors]:
            for c in ring.coords:
                owners.setdefault((round(c[0], 5), round(c[1], 5)), set()).add(i)

    def zv(i, x, y):
        k = (round(x, 5), round(y, 5))
        own = zf(pieces[i][1], x, y)
        near = [zf(pieces[j][1], x, y) for j in owners.get(k, ())]
        near = [z for z in near if abs(z - own) < STEP_MIN]
        return max(near) if near else own

    # roof: each plane polygon triangulated at its plane's heights
    area = 0.0
    for i, (p, fn) in enumerate(pieces):
        for t in shapely.constrained_delaunay_triangles(p).geoms:
            (ax, ay), (bx, by), (cx, cy) = list(t.exterior.coords)[:3]
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(cross) < 1e-4:
                continue
            if cross < 0:
                (bx, by), (cx, cy) = (cx, cy), (bx, by)
            mesh.tri(mesh.vert(ax, ay, zv(i, ax, ay)), mesh.vert(bx, by, zv(i, bx, by)),
                     mesh.vert(cx, cy, zv(i, cx, cy)), M["roof"], bid)
            area += abs(cross) / 2
    # steps: vertical faces along shared edges where the two planes really differ in height
    for i in range(len(pieces)):
        pi = pieces[i][0]
        for j in tree.query(pi, predicate="intersects"):
            if j <= i:
                continue
            pj = pieces[j][0]
            shared = shapely.intersection(pi.boundary, pj.boundary)
            for seg in getattr(shared, "geoms", [shared]):
                if seg.geom_type not in ("LineString", "LinearRing"):
                    continue
                cs = list(seg.coords)
                for (ax, ay), (bx, by) in zip(cs, cs[1:]):
                    za_i, zb_i, za_j, zb_j = zv(i, ax, ay), zv(i, bx, by), zv(j, ax, ay), zv(j, bx, by)
                    if max(abs(za_i - za_j), abs(zb_i - zb_j)) < 0.05:
                        continue
                    mesh.quad(mesh.vert(ax, ay, za_i), mesh.vert(bx, by, zb_i),
                              mesh.vert(bx, by, zb_j), mesh.vert(ax, ay, za_j), M[wall], bid)

    # walls: the outline cut at 1 m and wherever a plane boundary meets it; each wall piece is
    # topped by the plane above it, evaluated at its ends, so it meets that roof edge exactly
    q = poly.buffer(-0.3)
    corners = {tuple(np.round(c, 6)) for p, _ in pieces for ring in [p.exterior, *p.interiors] for c in ring.coords}
    edge = shapely.segmentize(poly, STEP)
    for ring in [edge.exterior, *edge.interiors]:
        pts = list(ring.coords)[:-1]
        on_ring = [c for c in corners if ring.distance(Point(c)) < 1e-4]
        # order every cut point along the ring
        d = sorted({round(ring.project(Point(p)), 6) for p in pts + on_ring})
        cuts = [ring.interpolate(s).coords[0] for s in d]
        for (x0, y0), (x1, y1) in zip(cuts, cuts[1:] + cuts[:1]):
            if math.hypot(x1 - x0, y1 - y0) < 1e-4:
                continue
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            k = plane_at(mx, my, inward(q, mx, my))
            a, b = mesh.vert(x0, y0, base), mesh.vert(x1, y1, base)
            c, e = mesh.vert(x1, y1, zv(k, x1, y1)), mesh.vert(x0, y0, zv(k, x0, y0))
            mesh.quad(a, b, c, e, M[wall], bid)

    def wall_top(x, y):
        return zv(plane_at(x, y, inward(q, x, y)), x, y)
    return area, wall_top


def add_lidar_building(mesh, poly, base, ground_max, f, M, bid, wall="wall"):
    """Walls whose tops follow the roof edge, and a roof that is the lidar surface.
    Prefers clean plane polygons (add_planar_building); falls back to the height field.
    Returns (projected roof area, function giving the wall top at an outline point)."""
    planar = add_planar_building(mesh, poly, base, ground_max, f, M, bid, wall)
    if planar is not None:
        add_lidar_building.planar = getattr(add_lidar_building, "planar", 0) + 1
        return planar
    add_lidar_building.fallback = getattr(add_lidar_building, "fallback", 0) + 1
    floor_z = ground_max + 2.4  # never let a roof dip below a storey on the uphill side
    edge = shapely.segmentize(poly, STEP)
    rings = [list(r.coords)[:-1] for r in [edge.exterior, *edge.interiors]]
    # roof points: outline (sampled 0.6 m inside, so eaves don't pick up the ground) + interior grid
    pts = [p for ring in rings for p in ring]
    minx, miny, maxx, maxy = poly.bounds
    gx, gy = np.meshgrid(np.arange(minx + STEP / 2, maxx, STEP), np.arange(miny + STEP / 2, maxy, STEP))
    gx, gy = gx.ravel(), gy.ravel()
    inner = poly.buffer(-0.45 * STEP)
    keep = shapely.contains_xy(inner, gx, gy) if not inner.is_empty else np.zeros(len(gx), bool)
    pts += list(zip(gx[keep], gy[keep]))
    P = np.array(pts)
    q = poly.buffer(-0.6)
    n_out = len(pts) - int(keep.sum())
    probe = np.array([inward(q, x, y) for x, y in P[:n_out]] + [tuple(p) for p in P[n_out:]])
    Z = np.maximum(RoofField.sample(f, probe[:, 0], probe[:, 1]), floor_z)
    zmap = {(round(x, 6), round(y, 6)): float(z) for (x, y), z in zip(P, Z)}

    # walls, segment by segment, tops at the roof edge
    for ring in rings:
        for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
            t0, t1 = zmap[(round(x0, 6), round(y0, 6))], zmap[(round(x1, 6), round(y1, 6))]
            a, b = mesh.vert(x0, y0, base), mesh.vert(x1, y1, base)
            c, d = mesh.vert(x1, y1, t1), mesh.vert(x0, y0, t0)
            mesh.quad(a, b, c, d, M[wall], bid)

    # roof
    tris = shapely.delaunay_triangles(MultiPoint(P))
    shapely.prepare(poly)
    vid, area = {}, 0.0
    for t in tris.geoms:
        if not poly.contains(t.centroid):
            continue
        (x0, y0), (x1, y1), (x2, y2) = list(t.exterior.coords)[:3]
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(cross) < 1e-3:
            continue
        corners = [(x0, y0), (x1, y1), (x2, y2)] if cross > 0 else [(x0, y0), (x2, y2), (x1, y1)]
        ids = []
        for x, y in corners:
            k = (round(x, 6), round(y, 6))
            if k not in vid:
                vid[k] = mesh.vert(x, y, zmap[k])
            ids.append(vid[k])
        mesh.tri(*ids, M["roof"], bid)
        area += abs(cross) / 2

    def wall_top(x, y):
        return float(np.maximum(RoofField.sample(f, *inward(q, x, y)), floor_z))
    return area, wall_top


def inward(q, x, y):
    """Nearest point on q (the outline shrunk inward) to (x, y): a probe just inside the wall."""
    from shapely.geometry import Point
    if q.is_empty:
        return x, y
    n = q.boundary.interpolate(q.boundary.project(Point(x, y)))
    return n.x, n.y
