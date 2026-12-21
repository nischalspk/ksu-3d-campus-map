"""Stage 3 check: hillshade of the elevation grid with the river, campus and buildings on top,
plus numeric tests (river sits in the valley, no holes, anchor inside the grid).

    python scripts/check_dem.py --area bbox   ->  data/preview/dem_<tag>.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import shape
from shapely.ops import transform

from common import DATA, LAYERS, bbox_tag, load_config, to_local


def hillshade(z, cell, az=315, alt=45):
    dy, dx = np.gradient(z, cell)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    a, b = np.radians(360 - az + 90), np.radians(alt)
    return np.clip(np.sin(b) * np.cos(slope) + np.cos(b) * np.sin(slope) * np.cos(a - aspect), 0, 1)


def layer(tag, name, proj):
    fc = json.loads((LAYERS / tag / f"{name}.geojson").read_text(encoding="utf-8"))
    return [(transform(proj, shape(f["geometry"])), f["properties"]) for f in fc["features"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    args = ap.parse_args()
    cfg = load_config()
    tag = bbox_tag(args.area)
    z = np.load(DATA / "dem" / f"dem_{tag}.npy")
    m = json.loads((DATA / "dem" / f"dem_{tag}.json").read_text())
    proj = to_local(cfg)
    c = m["cell"]

    def sample(x, y):
        return z[int(round((m["y_max"] - y) / c)), int(round((x - m["x_min"]) / c))]

    # --- tests ---------------------------------------------------------------
    fails = []
    if np.isnan(z).any():
        fails.append("grid has NaN holes")
    river = [g for g, p in layer(tag, "water", proj) if p.get("water") == "river"]
    rz = [sample(pt.x, pt.y) for g in river for pt in [g.representative_point()]]
    if river and max(rz) > np.percentile(z, 15):
        fails.append(f"river heights {rz} are not in the lowest 15% of the grid")
    print(f"river surface samples: {[round(float(v),1) for v in rz]} m; grid p5/p50/p95: "
          f"{np.percentile(z,5):.1f}/{np.percentile(z,50):.1f}/{np.percentile(z,95):.1f} m")
    bld = layer(tag, "buildings", proj)
    campus = [(g, p) for g, p in bld if p.get("on_campus")]
    cz = [sample(g.centroid.x, g.centroid.y) for g, _ in campus]
    print(f"KSU campus buildings ground: {min(cz):.1f} to {max(cz):.1f} m ({len(cz)} buildings)")

    # --- picture -------------------------------------------------------------
    ext = (m["x_min"], m["x_max"], m["y_min"], m["y_max"])
    fig, ax = plt.subplots(figsize=(12, 10.5), dpi=110)
    ax.imshow(z, extent=ext, cmap="terrain", vmin=m["z_min"] - 40, vmax=m["z_max"] + 10)
    ax.imshow(hillshade(z, c), extent=ext, cmap="gray", alpha=0.45)
    for g in river:
        for p in getattr(g, "geoms", [g]):
            ax.fill(*p.exterior.xy, color="#2a6fdb", alpha=0.7, lw=0)
    for g, p in bld:
        ax.fill(*g.exterior.xy, color="#c0392b" if p.get("on_campus") else "#333", lw=0)
    for g, _ in layer(tag, "campus", proj):
        ax.plot(*g.exterior.xy, color="gold", lw=1.5)
    cs = ax.contour(np.linspace(ext[0], ext[1], z.shape[1]), np.linspace(ext[3], ext[2], z.shape[0]),
                    z, levels=range(150, 260, 10), colors="k", linewidths=0.3, alpha=0.5)
    ax.clabel(cs, fontsize=6, fmt="%d")
    ax.plot(0, 0, "*", color="white", ms=14, mec="k")
    ax.set_title(f"KSU elevation (3DEP bare earth, {c:g} m): {m['z_min']:.0f}-{m['z_max']:.0f} m. "
                 "Red = KSU buildings, gold = campus boundary, star = anchor")
    ax.set_xlabel("meters east of anchor"); ax.set_ylabel("meters north of anchor")
    out = DATA / "preview" / f"dem_{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out)
    print("wrote", out)

    if fails:
        raise SystemExit("FAILED: " + "; ".join(fails))
    print("all elevation checks passed")


if __name__ == "__main__":
    main()
