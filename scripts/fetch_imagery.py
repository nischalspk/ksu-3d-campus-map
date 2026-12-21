"""Stage 8a: aerial imagery in three layers, plus the lidar surface for finding trees.

Imagery: NAIP 2024 (USDA, public domain, summer leaf-on, 0.6 m native) from Kentucky's kyraster
image services. Like the guide: sharp in the middle, medium over the town, coarse to the horizon.
Every layer is requested directly in the local frame (tmerc on the anchor, sent to the server as
WKT), so in Blender a layer's UV is just (x - x0) / size.

Lidar (KyFromAbove Phase 2): first-return surface (DSM) and bare earth (DEM), both 2 ft native,
in US survey feet, fetched over the detailed box at 1 m; their difference is the height of
whatever stands on the ground (nDSM) and is used to find trees in stage 8b.

    python scripts/fetch_imagery.py --area bbox [--only sharp,medium,coarse,lidar] [--force]
Output: data/imagery/<layer>.jpg + <layer>.json (extent), data/lidar/<tag>_{dsm,dtm}.npy + .json
"""
import argparse
import io
import json
import sys
import time

import numpy as np
import requests
import tifffile
from PIL import Image

from common import DATA, bbox_tag, load_config, local_crs, local_extent

Image.MAX_IMAGE_PIXELS = None
KY = "https://kyraster.ky.gov/arcgis/rest/services"
NAIP = f"{KY}/ImageServices/Ky_NAIP_2024_2FT/ImageServer/exportImage"
DSM = f"{KY}/ElevationServices/Ky_DSM_First_Return_2FT_Phase2/ImageServer/exportImage"
DTM = f"{KY}/ElevationServices/Ky_DEM_KYAPED_2FT_Phase2/ImageServer/exportImage"
HEADERS = {"User-Agent": "campus-3d-map-builder/0.1"}
FT = 1200 / 3937  # US survey foot in meters
TILE = 3000  # px per request

PHASE3 = f"{KY}/ImageServices/Ky_KYAPED_Phase3_3IN/ImageServer/exportImage"
# name: (half-size of the square in m, meters per pixel[, center x, center y, service]).
# Sharp covers the inner zone and more. campus3in is KyFromAbove 3-inch (leaf-off, so used only
# to color roofs of the campus buildings, which don't change with the season).
LAYERS = {"sharp": (1700, 0.6), "medium": (6500, 2.0), "coarse": (60000, 15.0),
          "campus3in": (700, 0.2, -80, -200, PHASE3)}


def get(url, params, tries=5):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=300)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM", b"\xff\xd8", b"\x89P"):
                return r.content
            last = f"HTTP {r.status_code}: {r.content[:200]!r}"
        except requests.RequestException as ex:
            last = repr(ex)
        print(f"   retry {i + 1}: {last}", flush=True)
        time.sleep(5 * (i + 1))
    sys.exit(f"download failed: {last}")


def fetch_grid(url, sr, x0, y0, x1, y1, res, bands, tiff=False):
    """Fetch [x0,x1]x[y0,y1] (local m) at res m/px in tiles; returns an array, row 0 = north."""
    W, H = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    out = None
    for r0 in range(0, H, TILE):
        for c0 in range(0, W, TILE):
            w, h = min(TILE, W - c0), min(TILE, H - r0)
            bb = (x0 + c0 * res, y1 - (r0 + h) * res, x0 + (c0 + w) * res, y1 - r0 * res)
            p = {"bbox": ",".join(f"{v:.3f}" for v in bb), "bboxSR": sr, "imageSR": sr, "size": f"{w},{h}",
                 "f": "image", "interpolation": "RSP_BilinearInterpolation"}
            if tiff:
                p.update(format="tiff", pixelType="F32", compression="None", noData=-9999)
            else:
                p.update(format="tiff", bandIds=bands, compression="None")
            a = tifffile.imread(io.BytesIO(get(url, p)))
            if out is None:
                out = np.zeros((H, W) + a.shape[2:], a.dtype)
            out[r0:r0 + h, c0:c0 + w] = a[:h, :w]
            print(f"   tile r{r0} c{c0} {w}x{h} ok", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    ap.add_argument("--only", default="sharp,medium,coarse,campus3in,lidar")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    tag = bbox_tag(args.area)
    sr = json.dumps({"wkt": local_crs(cfg).to_wkt("WKT1_ESRI")})
    want = args.only.split(",")

    img_dir = DATA / "imagery"; img_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in LAYERS.items():
        half, res = spec[:2]
        cx, cy, url = spec[2:] if len(spec) > 2 else (0, 0, NAIP)
        if name not in want:
            continue
        out = img_dir / f"{name}.jpg"
        if out.exists() and not args.force:
            print(f"cached: {out}"); continue
        print(f"{name}: {2 * half / 1000:g} km square at {res} m/px", flush=True)
        a = fetch_grid(url, sr, cx - half, cy - half, cx + half, cy + half, res, "0,1,2")
        Image.fromarray(a[..., :3]).save(out, quality=92)
        src = "NAIP 2024 (USDA FSA)" if url == NAIP else "KyFromAbove Phase 3, 3-inch"
        meta = {"source": src + ", via kyraster.ky.gov", "x_min": cx - half, "y_min": cy - half,
                "size": 2 * half, "res": res, "px": a.shape[1]}
        (img_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"   saved {out} {a.shape[1]}x{a.shape[0]}")

    if "lidar" in want:
        lid = DATA / "lidar"; lid.mkdir(parents=True, exist_ok=True)
        xmin, ymin, xmax, ymax = (np.floor(v) for v in local_extent(cfg, args.area))
        for name, url in (("dsm", DSM), ("dtm", DTM)):
            out = lid / f"{tag}_{name}.npy"
            if out.exists() and not args.force:
                print(f"cached: {out}"); continue
            print(f"lidar {name}: {xmax - xmin:.0f} x {ymax - ymin:.0f} m at 1 m", flush=True)
            a = fetch_grid(url, sr, xmin, ymin, xmax, ymax, 1.0, None, tiff=True).astype(np.float32)
            a = np.where(a < -1000, np.nan, a * FT).astype(np.float32)
            np.save(out, a)
            (lid / f"{tag}_{name}.json").write_text(json.dumps(
                {"x_min": float(xmin), "y_max": float(ymax), "res": 1.0, "units": "m (converted from US ft)",
                 "source": url.split("/")[-3], "nan_share": float(np.isnan(a).mean())}, indent=1))
            print(f"   saved {out} {a.shape}, NaN {100 * np.isnan(a).mean():.2f}%")


if __name__ == "__main__":
    main()
