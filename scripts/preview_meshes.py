"""Stage 6 check: an oblique matplotlib view of the meshes around the anchor, before Blender.

Draws the triangles within --radius of a center point, colored by material, with simple
sun shading. Slow for big areas on purpose: keep it to the core of campus.

    python scripts/preview_meshes.py --area bbox --radius 260  ->  data/preview/mesh_<tag>.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from common import DATA, bbox_tag

COLORS = {"wall": (0.82, 0.74, 0.64), "roof": (0.55, 0.55, 0.57), "glass": (0.18, 0.25, 0.33),
          "asphalt": (0.25, 0.25, 0.27), "sidewalk": (0.78, 0.77, 0.74), "marking": (0.95, 0.85, 0.3),
          "path": (0.72, 0.66, 0.55), "bridge": (0.5, 0.5, 0.5)}
CAMPUS_WALL = (0.66, 0.33, 0.25)  # brick red for KSU buildings, to tell them apart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    ap.add_argument("--radius", type=float, default=260)
    ap.add_argument("--cx", type=float, default=-60)
    ap.add_argument("--cy", type=float, default=80)
    args = ap.parse_args()
    tag = bbox_tag(args.area)
    d = DATA / "mesh" / tag
    man = json.loads((d / "manifest.json").read_text())
    table = json.loads((d / "buildings_table.json").read_text())
    mats = man["materials"]
    sun = np.array([-0.5, -0.6, 0.62]); sun /= np.linalg.norm(sun)

    polys, cols = [], []
    for name in ("inner_streets", "inner_buildings", "bridges"):
        z = np.load(d / f"{name}.npz")
        v, t, m, b = z["verts"], z["tris"], z["mat"], z["bid"]
        tri = v[t]
        c = tri.mean(axis=1)
        keep = np.hypot(c[:, 0] - args.cx, c[:, 1] - args.cy) < args.radius
        tri, m, b = tri[keep], m[keep], b[keep]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        shade = 0.45 + 0.55 * np.clip(n @ sun, 0, 1)
        for i in range(len(tri)):
            base = COLORS[mats[m[i]]]
            if mats[m[i]] == "wall" and b[i] >= 0 and table[b[i]]["on_campus"]:
                base = CAMPUS_WALL
            polys.append(tri[i]); cols.append(tuple(np.clip(np.array(base) * shade[i], 0, 1)))

    # ground: a coarse terrain patch from the DEM under the same area
    g = np.load(DATA / "dem" / f"dem_{tag}.npy")
    meta = json.loads((DATA / "dem" / f"dem_{tag}.json").read_text())
    step = 5
    xs = np.arange(args.cx - args.radius, args.cx + args.radius, step * meta["cell"])
    ys = np.arange(args.cy - args.radius, args.cy + args.radius, step * meta["cell"])
    X, Y = np.meshgrid(xs, ys)
    Z = g[((meta["y_max"] - Y) / meta["cell"]).astype(int), ((X - meta["x_min"]) / meta["cell"]).astype(int)] - man["z0"]

    fig = plt.figure(figsize=(14, 10), dpi=120)
    ax = fig.add_subplot(projection="3d")
    # ground goes in the same collection, so matplotlib depth-sorts it with everything else
    gz = Z - 0.2
    for i in range(len(ys) - 1):
        for j in range(len(xs) - 1):
            q = [(X[i, j], Y[i, j], gz[i, j]), (X[i, j + 1], Y[i, j + 1], gz[i, j + 1]),
                 (X[i + 1, j + 1], Y[i + 1, j + 1], gz[i + 1, j + 1]), (X[i + 1, j], Y[i + 1, j], gz[i + 1, j])]
            polys.append(np.array(q)); cols.append((0.55, 0.68, 0.45))
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors="none"))
    r = args.radius
    ax.set_xlim(args.cx - r, args.cx + r); ax.set_ylim(args.cy - r, args.cy + r)
    zc = float(np.median(Z))
    ax.set_zlim(zc - r * 0.35, zc + r * 0.35)
    ax.set_box_aspect((1, 1, 0.35))
    ax.view_init(elev=38, azim=-60)
    ax.set_axis_off()
    ax.set_title(f"Stage 6 meshes around campus core ({len(polys):,} triangles; KSU walls in brick red)")
    out = DATA / "preview" / f"mesh_{tag}.png"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out, len(polys), "triangles")


if __name__ == "__main__":
    main()
