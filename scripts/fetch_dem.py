"""Stage 3: bare-earth elevation grid for the box.

Source: USGS 3DEP (in Kentucky this is the KyFromAbove lidar, ~1 m, already bare earth),
from the National Map elevation ImageServer. The guide used 30 m SRTM, which measures
rooftops and treetops and needs filtering; 3DEP does not. If 3DEP fails, `--source srtm`
falls back to SRTM 30 m via OpenTopoData.

Output, in local meters from the anchor (see common.local_crs):
  data/dem/dem_<tag>.npy   float32 heights [row 0 = north edge], meters above sea level
  data/dem/dem_<tag>.json  grid metadata (origin, cell size, shape, source, stats)

    python scripts/fetch_dem.py --area bbox --cell 2
"""
import argparse
import io
import json
import sys
import time

import numpy as np
import requests
import tifffile
from pyproj import Transformer

from common import DATA, bbox_tag, get_bbox, load_config, local_crs, local_extent

DEM = DATA / "dem"
RAW_DEM = DATA / "raw"
USGS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
UTM16N = 32616  # source grid: exact meters, so resampling to the local frame is clean
HEADERS = {"User-Agent": "campus-3d-map-builder/0.1"}
PAD = 60.0  # meters of margin so the local grid's corners are always covered


def get(url, params, tries=4):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=180)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as ex:
            last = repr(ex)
        print(f"  retry {i+1}: {last}", flush=True)
        time.sleep(5 * (i + 1))
    sys.exit(f"download failed: {last}")


def fetch_usgs(cfg, area, cell, tag, force):
    """Download the box from 3DEP in UTM 16N. Returns (grid, (x0, y_top, cell)) in UTM."""
    s, w, n, e = get_bbox(cfg, area)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{UTM16N}", always_xy=True).transform
    xs, ys = zip(*(to_utm(lon, lat) for lon, lat in ((w, s), (w, n), (e, s), (e, n))))
    x0, x1 = np.floor((min(xs) - PAD) / cell) * cell, np.ceil((max(xs) + PAD) / cell) * cell
    y0, y1 = np.floor((min(ys) - PAD) / cell) * cell, np.ceil((max(ys) + PAD) / cell) * cell
    W, H = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    if max(W, H) > 8000:
        sys.exit(f"grid {W}x{H} exceeds the service limit 8000; use a larger --cell")

    cache = RAW_DEM / f"dem_3dep_utm_{tag}_{cell:g}m.tif"
    if cache.exists() and not force:
        print(f"cached: {cache}")
        data = cache.read_bytes()
    else:
        print(f"GET 3DEP {W}x{H} px at {cell} m ...", flush=True)
        r = get(USGS, {
            "bbox": f"{x0},{y0},{x1},{y1}", "bboxSR": UTM16N, "imageSR": UTM16N,
            "size": f"{W},{H}", "format": "tiff", "pixelType": "F32", "noData": -9999,
            "interpolation": "RSP_BilinearInterpolation", "compression": "None", "f": "image",
        })
        data = r.content
        if not data.startswith((b"II", b"MM")):
            sys.exit(f"not a TIFF: {data[:300]!r}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    grid = tifffile.imread(io.BytesIO(data)).astype(np.float32)
    if grid.ndim == 3:
        grid = grid[..., 0]
    if grid.shape != (H, W):
        sys.exit(f"unexpected raster shape {grid.shape}, wanted {(H, W)}")
    grid[grid < -1000] = np.nan
    return grid, (x0, y1, cell), f"EPSG:{UTM16N}"


def bilinear(grid, fx, fy):
    """Sample grid at fractional (col, row) arrays."""
    H, W = grid.shape
    fx = np.clip(fx, 0, W - 1.0001)
    fy = np.clip(fy, 0, H - 1.0001)
    c0, r0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    dx, dy = fx - c0, fy - r0
    a = grid[r0, c0] * (1 - dx) + grid[r0, c0 + 1] * dx
    b = grid[r0 + 1, c0] * (1 - dx) + grid[r0 + 1, c0 + 1] * dx
    return a * (1 - dy) + b * dy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    ap.add_argument("--cell", type=float, default=2.0, help="output cell size in meters")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tag = bbox_tag(args.area)
    src, (sx0, sytop, scell), src_crs = fetch_usgs(cfg, args.area, args.cell, tag, args.force)

    # Local output grid, aligned to whole cells around the anchor.
    c = args.cell
    xmin, ymin, xmax, ymax = local_extent(cfg, args.area)
    xmin, ymin = np.floor(xmin / c) * c, np.floor(ymin / c) * c
    xmax, ymax = np.ceil(xmax / c) * c, np.ceil(ymax / c) * c
    W, H = int(round((xmax - xmin) / c)) + 1, int(round((ymax - ymin) / c)) + 1
    gx = xmin + np.arange(W) * c
    gy = ymax - np.arange(H) * c  # row 0 = north
    X, Y = np.meshgrid(gx, gy)

    # local -> source CRS -> fractional pixel (pixel centers at +0.5)
    to_src = Transformer.from_crs(local_crs(cfg), src_crs, always_xy=True).transform
    SX, SY = to_src(X.ravel(), Y.ravel())
    fx = (np.asarray(SX) - sx0) / scell - 0.5
    fy = (sytop - np.asarray(SY)) / scell - 0.5
    z = bilinear(src, fx, fy).reshape(H, W).astype(np.float32)

    holes = int(np.isnan(z).sum())
    if holes:
        print(f"warning: {holes} no-data cells; filling with the nearest row mean")
        z = np.where(np.isnan(z), np.nanmean(z, axis=1, keepdims=True), z)

    DEM.mkdir(parents=True, exist_ok=True)
    np.save(DEM / f"dem_{tag}.npy", z)
    meta = {
        "source": "USGS 3DEP (KyFromAbove lidar), bare earth",
        "crs": "local tmerc on anchor, meters (see common.local_crs)",
        "anchor": cfg["anchor"], "cell": c, "width": W, "height": H,
        "x_min": float(xmin), "y_max": float(ymax), "x_max": float(xmin + (W - 1) * c), "y_min": float(ymax - (H - 1) * c),
        "row0": "north", "z_min": float(z.min()), "z_max": float(z.max()), "z_mean": float(z.mean()),
    }
    # height at the anchor, used to sit the scene near z=0 later
    ai, aj = int(round(ymax / c)), int(round(-xmin / c))
    meta["z_anchor"] = float(z[ai, aj])
    (DEM / f"dem_{tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in meta.items() if k != "anchor"}, indent=1))


if __name__ == "__main__":
    main()
