"""Stage 5: one top-down picture of the whole box before opening Blender, plus layer tests.

Buildings colored by height, river and ponds blue, green areas green, roads gray, the inner
zone as a dashed circle, the anchor as a star. Not pretty and not meant to be: it is for
catching a wrong box, a missing layer or collapsed heights while they are cheap to fix.
A second panel zooms on the inner zone with campus building names.

    python scripts/check_map.py --area bbox   ->  data/preview/check_<tag>.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from shapely.geometry import Point, shape

from common import DATA, bbox_tag, load_config, local_extent

PROC = DATA / "processed"


def load(tag, name):
    p = PROC / tag / f"{name}.geojson"
    return [(shape(f["geometry"]), f["properties"]) for f in json.loads(p.read_text(encoding="utf-8"))["features"]]


def rings(g):
    for p in getattr(g, "geoms", [g]):
        if p.geom_type == "Polygon":
            yield p


def draw(ax, L, norm, cmap, label_campus=False):
    for g, _ in L["green"]:
        for p in rings(g):
            ax.fill(*p.exterior.xy, color="#9fd39b", lw=0, zorder=1)
    for g, _ in L["parking"]:
        for p in rings(g):
            ax.fill(*p.exterior.xy, color="#d8d8d8", lw=0, zorder=1)
    for g, _ in L["water"]:
        for p in rings(g):
            ax.fill(*p.exterior.xy, color="#3d7fd9", lw=0, zorder=2)
    for name, color, lw in (("waterways", "#3d7fd9", 0.8), ("paths", "#b5a58c", 0.4),
                            ("roads", "#666", 0.9), ("railways", "#7a3b9a", 1.0)):
        for g, _ in L[name]:
            for l in getattr(g, "geoms", [g]):
                ax.plot(*l.xy, color=color, lw=lw, zorder=3)
    for g, p in L["buildings"]:
        ax.fill(*g.exterior.xy, color=cmap(norm(p["height"])), lw=0.2 if label_campus else 0,
                edgecolor="k", zorder=4)
        if label_campus and p["on_campus"] and p["name"]:
            c = g.representative_point()
            ax.text(c.x, c.y, p["name"].split("/")[0].replace("Hall", "H.")[:22], fontsize=6,
                    ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    for g, _ in L["campus"]:
        for p in rings(g):
            ax.plot(*p.exterior.xy, color="gold", lw=1.4, zorder=5)
    for g, _ in L["trees"]:
        if g.geom_type == "Point":
            ax.plot(g.x, g.y, ".", color="#1e6b2a", ms=3, zorder=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()
    cfg = load_config()
    tag = bbox_tag(args.area)
    L = {n: load(tag, n) for n in ("buildings", "roads", "paths", "railways", "water", "waterways",
                                   "green", "parking", "trees", "campus")}
    xmin, ymin, xmax, ymax = local_extent(cfg, args.area)
    R = cfg["inner_zone_radius_m"]

    # --- tests ---------------------------------------------------------------------
    fails, notes = [], []
    for name in ("buildings", "roads", "water", "campus"):
        if not L[name]:
            fails.append(f"layer {name} is empty")
    hs = np.array([p["height"] for _, p in L["buildings"]])
    if len(hs) and hs.std() < 1.0:
        fails.append(f"heights collapsed (std {hs.std():.2f} m)")
    outside = [p["osm_id"] for g, p in L["buildings"]
               if not (xmin - 5 <= g.centroid.x <= xmax + 5 and ymin - 5 <= g.centroid.y <= ymax + 5)]
    if outside:
        fails.append(f"{len(outside)} buildings outside the box")
    if not any(g.contains(Point(0, 0)) or g.distance(Point(0, 0)) < 50 for g, _ in L["campus"]):
        fails.append("anchor is not on the KSU campus")
    water = [g for g, _ in L["water"]]
    wet = [p["osm_id"] for g, p in L["buildings"] if any(w.contains(g.centroid) for w in water)]
    if wet:
        notes.append(f"{len(wet)} buildings stand in water: {wet[:5]}")
    # building coverage per 500 m tile, to spot neighborhoods missing from OSM
    tiles = {}
    for g, _ in L["buildings"]:
        k = (int(np.floor(g.centroid.x / 500)), int(np.floor(g.centroid.y / 500)))
        tiles[k] = tiles.get(k, 0) + 1
    road_len = {}
    for g, p in L["roads"]:
        if p.get("highway") in ("residential", "living_street"):
            c = g.interpolate(0.5, normalized=True)
            k = (int(np.floor(c.x / 500)), int(np.floor(c.y / 500)))
            road_len[k] = road_len.get(k, 0) + g.length
    sparse = sorted(((k, int(v), tiles.get(k, 0)) for k, v in road_len.items()
                     if v > 1500 and tiles.get(k, 0) < 0.01 * v), key=lambda t: -t[1])
    if sparse:
        notes.append("500 m tiles with residential streets but few buildings "
                     "(likely missing from OSM): " + ", ".join(
                         f"({k[0]*500},{k[1]*500}) {l} m street/{n} bldg" for k, l, n in sparse[:8]))

    # --- picture -------------------------------------------------------------------
    cmap = plt.get_cmap("plasma")
    norm = Normalize(0, max(25, float(np.percentile(hs, 99))))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(22, 10.5), dpi=110, gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in (a1, a2):
        ax.set_facecolor("#f3efe6")
        draw(ax, L, norm, cmap, label_campus=(ax is a2))
        ax.add_patch(plt.Circle((0, 0), R, fill=False, ls="--", lw=1.2, color="k", zorder=7))
        ax.plot(0, 0, "*", color="white", ms=16, mec="k", zorder=8)
        ax.set_aspect("equal")
    a1.set_xlim(xmin, xmax); a1.set_ylim(ymin, ymax)
    a1.set_title(f"KSU check map: {len(L['buildings'])} buildings by height, dashed = {R} m inner zone")
    a2.set_xlim(-R, R); a2.set_ylim(-R, R)
    a2.set_title("Inner zone, KSU buildings named (gold = campus boundary)")
    fig.colorbar(ScalarMappable(norm, cmap), ax=[a1, a2], shrink=0.6, label="building height (m)")
    out = DATA / "preview" / f"check_{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)

    for n in notes:
        print("NOTE:", n)
    if fails:
        raise SystemExit("FAILED: " + "; ".join(fails))
    print("all map checks passed")


if __name__ == "__main__":
    main()
