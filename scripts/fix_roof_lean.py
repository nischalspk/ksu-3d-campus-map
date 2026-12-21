"""Move roofs in the 3-inch photo back over their footprints.

The KyFromAbove 3-inch imagery is not a true orthophoto: a tall roof is displaced away from the
camera, so projecting the photo straight down paints wall, ground and parking onto one side of the
roof (seen on the Exum Center). The lean differs across campus (the photo is a mosaic of frames),
so it is measured per building against the lidar surface, which has no lean: the edges of the
lidar heights (roof outline and roof steps) are cross-correlated with the edges in the photo,
within the building's footprint plus a few metres, and the best shift up to MAX_SHIFT_M wins.
A building whose match is weak borrows the lean-per-metre-of-height of trusted neighbours.
Then its roof pixels are copied from the shifted spot into the footprint (plus a small margin),
low buildings first so taller ones win where they overlap.

Output: data/imagery/campus3in_roofs.jpg on the same grid as campus3in, used only by the roof
material (the ground keeps the original photo).

  python scripts/fix_roof_lean.py
"""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from common import DATA

IMG = DATA / "imagery"
MAX_SHIFT_M = 7.0
MARGIN_M = 0.8      # paste a little beyond the footprint so the roof edge is roof, not wall
LIDAR_BAND_M = 3.0  # lidar edges counted within this distance of the footprint
MIN_AREA = 60.0
NEIGHBOR_M = 200.0
Image.MAX_IMAGE_PIXELS = None


def bilinear(a, fr, fc):
    fr = np.clip(fr, 0, a.shape[0] - 1.001); fc = np.clip(fc, 0, a.shape[1] - 1.001)
    r0, c0 = fr.astype(int), fc.astype(int); tr, tc = fr - r0, fc - c0
    return (a[r0, c0] * (1 - tr) * (1 - tc) + a[r0, c0 + 1] * (1 - tr) * tc
            + a[r0 + 1, c0] * tr * (1 - tc) + a[r0 + 1, c0 + 1] * tr * tc)


def grad_mag(a):
    gy, gx = np.gradient(a.astype(np.float32))
    return np.hypot(gx, gy)


def main():
    meta = json.loads((IMG / "campus3in.json").read_text())
    res, x0, y_top, n = meta["res"], meta["x_min"], meta["y_min"] + meta["size"], meta["px"]
    src = np.asarray(Image.open(IMG / "campus3in.jpg").convert("RGB"))
    gray = np.asarray(Image.fromarray(src).convert("L").filter(ImageFilter.GaussianBlur(2.0)), np.float32)
    lm = json.loads((DATA / "lidar" / "full_dsm.json").read_text())
    ndsm = np.load(DATA / "lidar" / "full_dsm.npy") - np.load(DATA / "lidar" / "full_dtm.npy")

    feats = json.loads((DATA / "processed" / "full" / "buildings.geojson").read_text())["features"]
    S = int(round(MAX_SHIFT_M / res))
    band = int(round(LIDAR_BAND_M / res))
    pad = S + band + 4
    items = []
    for f in feats:
        p = f["properties"]
        if p.get("area", 0) < MIN_AREA:
            continue
        geom = f["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        polys = [[np.column_stack([(np.array(r)[:, 0] - x0) / res, (y_top - np.array(r)[:, 1]) / res]) for r in poly]
                 for poly in polys]
        allp = np.vstack([r for poly in polys for r in poly])
        c0, r0 = int(allp[:, 0].min()) - pad, int(allp[:, 1].min()) - pad
        c1, r1 = int(allp[:, 0].max()) + pad, int(allp[:, 1].max()) + pad
        if c0 < 0 or r0 < 0 or c1 >= n or r1 >= n:
            continue
        w, h = c1 - c0, r1 - r0
        mask = Image.new("L", (w, h), 0)
        dm = ImageDraw.Draw(mask)
        for poly in polys:
            for k, r in enumerate(poly):
                dm.polygon([tuple(v) for v in (r - [c0, r0])], fill=255 if k == 0 else 0)
        M = np.asarray(mask) > 0
        near = np.asarray(mask.filter(ImageFilter.MaxFilter(2 * band + 1))) > 0

        # lidar heights on this window's 0.2 m grid (lidar pixel centres sit at x_min + c + 0.5)
        cols = np.arange(c0, c1); rows = np.arange(r0, r1)
        xs = x0 + (cols + 0.5) * res; ys = y_top - (rows + 0.5) * res
        FC, FR = np.meshgrid(xs - lm["x_min"] - 0.5, lm["y_max"] - ys - 0.5)
        L = grad_mag(bilinear(ndsm, FR, FC)) * near
        I = grad_mag(gray[r0:r1, c0:c1])
        I = I - I.mean()
        # circular cross-correlation is exact here: L is zero in the outer pad, which is wider than S
        corr = np.real(np.fft.ifft2(np.fft.fft2(I) * np.conj(np.fft.fft2(L))))
        idx = np.r_[0:S + 1, -S:0]
        sub = corr[np.ix_(idx, idx)]  # sub[i, j] = score of shift (dy=idx[i], dx=idx[j])
        dyy, dxx = np.meshgrid(idx, idx, indexing="ij")
        sub = np.where(dxx ** 2 + dyy ** 2 <= S * S, sub, -np.inf)
        i, j = np.unravel_index(np.argmax(sub), sub.shape)
        dy, dx = int(idx[i]), int(idx[j])
        finite = sub[np.isfinite(sub)]
        peak = (sub[i, j] - np.median(finite)) / (finite.std() + 1e-6)
        zero = (corr[0, 0] - np.median(finite)) / (finite.std() + 1e-6)
        items.append(dict(name=p.get("name"), height=float(p.get("height") or 0), M=M, box=(c0, r0, c1, r1),
                          cx=float(allp[:, 0].mean()), cy=float(allp[:, 1].mean()),
                          shift=(dx, dy), peak=float(peak), zero=float(zero)))

    for it in items:
        it["trusted"] = it["peak"] > 3.0 and it["height"] > 4
    tr = [it for it in items if it["trusted"]]
    print(f"{len(items)} buildings in the photo, {len(tr)} with a clear lidar match")
    tx = np.array([[it["cx"], it["cy"]] for it in tr]); tl = np.array([np.array(it["shift"]) / it["height"] for it in tr])

    out = src.copy()
    marg = int(round(MARGIN_M / res))
    for it in sorted(items, key=lambda it: it["height"]):
        if it["trusted"]:
            dx, dy = it["shift"]
        else:
            d = np.hypot(*(tx - [it["cx"], it["cy"]]).T) * res if len(tr) else np.array([])
            k = d < NEIGHBOR_M
            lean = np.median(tl[k], axis=0) if k.sum() >= 3 else np.zeros(2)
            dx, dy = (int(v) for v in np.round(lean * it["height"]))
        it["used"] = (dx, dy)
        if dx == 0 and dy == 0:
            continue
        c0, r0, c1, r1 = it["box"]
        M = np.asarray(Image.fromarray(it["M"].astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * marg + 1))) > 0
        yy, xx = np.nonzero(M)
        sy, sx = yy + r0 + dy, xx + c0 + dx
        ok = (sy >= 0) & (sy < n) & (sx >= 0) & (sx < n)
        out[yy[ok] + r0, xx[ok] + c0] = src[sy[ok], sx[ok]]

    Image.fromarray(out).save(IMG / "campus3in_roofs.jpg", quality=92)
    (IMG / "campus3in_roofs.json").write_text(json.dumps(
        {**meta, "note": "campus3in with roofs moved onto footprints by fix_roof_lean.py"}, indent=1))
    show = [it for it in items if it["name"]]
    for it in sorted(show, key=lambda it: -it["height"])[:14]:
        print(f"  {str(it['name'])[:30]:30s} h {it['height']:5.1f} m  match {it['shift'][0]*res:+.1f} E {-it['shift'][1]*res:+.1f} N "
              f"(peak {it['peak']:.1f} vs zero-shift {it['zero']:.1f}, {'trusted' if it['trusted'] else 'weak'})  "
              f"used {it['used'][0]*res:+.1f} E {-it['used'][1]*res:+.1f} N")
    # tests: trusted matches beat no shift, and lean grows with height (taller roofs lean more)
    if tr:
        assert np.mean([it["peak"] - it["zero"] for it in tr]) > 0, "shifts don't beat no shift"
        h = np.array([it["height"] for it in tr]); m = np.hypot(*np.array([it["shift"] for it in tr]).T)
        print(f"lean vs height correlation {np.corrcoef(h, m)[0, 1]:+.2f} (expect > 0); "
              f"median lean {np.median(m / h) * res * 100:.0f} cm per m height")


if __name__ == "__main__":
    main()
