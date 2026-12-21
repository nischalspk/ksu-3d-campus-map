"""Stage 9: what the map doesn't know: roof shapes and landmarks.

Roofs (inner zone). OSM rarely has roof shapes, but the lidar does: a flat roof is the same
height all over, a pitched roof spreads between eave and ridge. If heights are spread evenly
between eave and ridge, the median sits halfway and the 90th percentile 90% of the way up, so
    rise  = (p90 - p50) / 0.4,   eave = p50 - rise / 2,   ridge = p50 + rise / 2.
A rise of at least ROOF_MIN_RISE makes a pitched roof, the rest stay flat, so the town comes
out as the real mix. The pitched shape is a hip roof that works for any footprint (L, U,
courtyards, slivers): height grows with distance from the outline until it reaches the ridge.
It is a height field over the footprint, so it always closes and always faces up.

Landmarks (config campus_heights.json, landmark: true). Plain stone, no windows, and a dome
measured from the lidar: the dome stands where the lidar peaks, its radius is the size of the
high blob around the peak, and its top is the lidar maximum.
"""
import math

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Point

ROOF_MIN_RISE = 1.2   # m between eave and ridge to call a roof pitched
ROOF_MAX_SLOPE = 0.9  # rise per meter of half-width (~42 deg), caps lidar noise and trees
GRID = 1.5            # interior sample spacing for the roof surface (m)


def roof_shape(p, base_h_top, ground_max, ground_mean):
    """Return ('flat', top_z) or ('hip', eave_z, rise) from the building's lidar profile.
    base_h_top is the roof_z from stage 4 (mean ground + median height)."""
    p50, p90 = p.get("lidar_p50"), p.get("lidar_p90")
    if p50 is None or p90 is None or p.get("height_source") != "lidar":
        return ("flat", base_h_top)
    rise = (p90 - p50) / 0.4
    if rise < ROOF_MIN_RISE:
        return ("flat", base_h_top)
    eave = base_h_top - rise / 2
    # keep at least a storey of wall on the uphill side
    eave = max(eave, ground_max + 2.4, ground_mean + 2.4)
    return ("hip", eave, rise)


def hip_points(poly, rise):
    """Roof vertices: outline densified + an interior grid; z offset = rise * dist / max_dist,
    with the slope capped so narrow wings don't spike."""
    edge = shapely.segmentize(poly, GRID)
    pts = [c for ring in [edge.exterior, *edge.interiors] for c in list(ring.coords)[:-1]]
    minx, miny, maxx, maxy = poly.bounds
    gx, gy = np.meshgrid(np.arange(minx + GRID / 2, maxx, GRID), np.arange(miny + GRID / 2, maxy, GRID))
    gx, gy = gx.ravel(), gy.ravel()
    inner = poly.buffer(-GRID * 0.4)
    keep = shapely.contains_xy(inner, gx, gy) if not inner.is_empty else np.zeros(len(gx), bool)
    pts += list(zip(gx[keep], gy[keep]))
    P = np.array(pts)
    d = shapely.distance(poly.boundary, shapely.points(P))
    dmax = max(float(d.max()), 1e-6)
    off = np.minimum(d * max(rise / dmax, 0.0), d * ROOF_MAX_SLOPE)
    off = np.minimum(off, rise)
    return P, off


def add_hip_roof(mesh, poly, eave, rise, mat, bid):
    """Triangulate the roof points (Delaunay), keep triangles inside the footprint, lift by the
    hip offsets. Returns the projected roof area so the caller can check the roof closes."""
    P, off = hip_points(poly, rise)
    tris = shapely.delaunay_triangles(MultiPoint(P), only_edges=False)
    index = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(P)}
    shapely.prepare(poly)
    vid = {}
    area = 0.0
    for t in tris.geoms:
        c = t.centroid
        if not poly.contains(c):
            continue
        (x0, y0), (x1, y1), (x2, y2) = list(t.exterior.coords)[:3]
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(cross) < 1e-3:
            continue
        corners = [(x0, y0), (x1, y1), (x2, y2)] if cross > 0 else [(x0, y0), (x2, y2), (x1, y1)]
        ids = []
        for x, y in corners:
            k = index[(round(x, 6), round(y, 6))]
            if k not in vid:
                vid[k] = mesh.vert(x, y, eave + float(off[k]))
            ids.append(vid[k])
        mesh.tri(*ids, mat, bid)
        area += abs(cross) / 2
    return area


# --- landmarks ---------------------------------------------------------------------
def dome_from_lidar(lidar, poly, body_h):
    """Center, radius and top height (above ground) of the tallest feature on the footprint."""
    minx, miny, maxx, maxy = poly.bounds
    c0, c1 = int(minx - lidar.x0), int(math.ceil(maxx - lidar.x0))
    r0, r1 = int(lidar.y1 - maxy), int(math.ceil(lidar.y1 - miny))
    win = lidar.ndsm[r0:r1, c0:c1]
    cx, cy = np.meshgrid(lidar.x0 + 0.5 + np.arange(c0, c1), lidar.y1 - 0.5 - np.arange(r0, r1))
    inside = shapely.contains_xy(poly, cx, cy)
    h = np.where(inside, win, 0)
    top = float(h.max())
    if top < body_h + 4:
        return None
    i, j = np.unravel_index(np.argmax(h), h.shape)
    px, py = float(cx[i, j]), float(cy[i, j])
    # pixels clearly above the body roof within 30 m of the peak = the drum + dome footprint
    high = (h > body_h + 0.35 * (top - body_h)) & (np.hypot(cx - px, cy - py) < 30)
    r = max(2.5, math.sqrt(high.sum() / math.pi))
    # centroid of the high blob is steadier than the single highest pixel (lantern / spire)
    px, py = float(cx[high].mean()), float(cy[high].mean())
    return px, py, r, top


def add_dome(mesh, cx, cy, r, z_roof, z_top, mats, bid, seg=32):
    """Drum (cylinder) + dome (half-ellipsoid) + lantern, all closed. Returns parts' heights."""
    lantern_h = 0.12 * (z_top - z_roof)
    dome_h = min(1.1 * r, 0.45 * (z_top - z_roof))
    z_dome = z_top - lantern_h - dome_h
    z_drum0 = z_roof

    def ring(z, rad):
        return [mesh.vert(cx + rad * math.cos(2 * math.pi * k / seg), cy + rad * math.sin(2 * math.pi * k / seg), z)
                for k in range(seg)]

    def band(a, b, mat):  # a below b, CCW seen from outside
        for k in range(seg):
            k2 = (k + 1) % seg
            mesh.quad(a[k], a[k2], b[k2], b[k], mat, bid)

    # drum
    lo, hi = ring(z_drum0, r), ring(z_dome, r)
    band(lo, hi, mats["stone"])
    # dome: rings up a quarter ellipse
    prev = hi
    steps = 8
    for s in range(1, steps + 1):
        a = (math.pi / 2) * s / steps
        rad, z = r * math.cos(a), z_dome + dome_h * math.sin(a)
        if s == steps:
            rad = 0.2 * r  # leave an opening for the lantern
        cur = ring(z, max(rad, 0.2 * r))
        band(prev, cur, mats["dome"])
        prev = cur
    # lantern (small drum + cap)
    top = ring(z_top, 0.2 * r)
    band(prev, top, mats["stone"])
    c = mesh.vert(cx, cy, z_top + 0.25 * r)
    for k in range(seg):
        mesh.tri(top[k], top[(k + 1) % seg], c, mats["dome"], bid)
    return {"drum_top": z_dome, "dome_top": z_dome + dome_h, "lantern_top": z_top}
