"""Stage 8 prep: coarser terrain rings around the detailed box, so the ground reaches the horizon.

  mid : 13 km square at 10 m   (under the medium imagery layer)
  far : 120 km square at 150 m (under the coarse imagery layer)
Both from USGS 3DEP, requested straight in the local frame. Each ring also stores the earth's
curvature drop (d^2 / 2R): about 3 m at 6.5 km and 280 m at 60 km, which is what makes a distant
horizon look right. Blender cuts each ring's middle out where the finer terrain is.

    python scripts/fetch_dem_rings.py --area bbox
Output: data/dem/ring_{mid,far}.npy (+ .json), z in meters above sea level, row 0 = north.
"""
import argparse
import io
import json

import numpy as np
import tifffile

from common import DATA, load_config, local_crs
from fetch_dem import USGS, get

RINGS = {"mid": (6500, 10.0), "far": (60000, 150.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="bbox")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    sr = json.dumps({"wkt": local_crs(cfg).to_wkt("WKT1_ESRI")})
    for name, (half, res) in RINGS.items():
        out = DATA / "dem" / f"ring_{name}.npy"
        if out.exists() and not args.force:
            print("cached:", out); continue
        n = int(round(2 * half / res)) + 1
        # pixel centers land on -half, -half+res, ..., +half
        bb = (-half - res / 2, -half - res / 2, half + res / 2, half + res / 2)
        r = get(USGS, {"bbox": ",".join(map(str, bb)), "bboxSR": sr, "imageSR": sr, "size": f"{n},{n}",
                       "format": "tiff", "pixelType": "F32", "noData": -9999,
                       "interpolation": "RSP_BilinearInterpolation", "compression": "None", "f": "image"})
        z = tifffile.imread(io.BytesIO(r.content)).astype(np.float32)
        z = z[..., 0] if z.ndim == 3 else z
        bad = z < -1000
        if bad.any():
            z[bad] = np.nanmedian(np.where(bad, np.nan, z))
        np.save(out, z)
        meta = {"half": half, "res": res, "n": n, "x_min": -half, "y_max": half, "row0": "north",
                "z_min": float(z.min()), "z_max": float(z.max()), "no_data_share": float(bad.mean()),
                "earth_radius_m": 6371000.0}
        (DATA / "dem" / f"ring_{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"{name}: {n}x{n} at {res} m, z {z.min():.0f}-{z.max():.0f} m, no-data {100 * bad.mean():.2f}% -> {out}")


if __name__ == "__main__":
    main()
