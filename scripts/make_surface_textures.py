"""Close-range paving textures for the browser map: concrete slabs and brick pavers.

The viewer uses them as brightness patterns only (the aerial photo keeps the colors), so they are greyscale.
Both tile seamlessly; u runs along the walkway, v across it (the viewer turns them to follow each walk).

  concrete_detail.jpg  1024 px = 3.0 m: 1.5 m slabs, sawn joints across the walk (strong) and along it
                       (faint), slab-to-slab tone, aggregate grain, a few stains
  brick_detail.jpg     1024 px = 1.6 m: 20 x 10 cm pavers in running bond, sand joints, per-paver tone and
                       slightly worn (lighter) faces

Means are linear luminance, which the viewer divides by so the photo's brightness is kept on average.
Run: python make_surface_textures.py   ->  data/assets/generated/{concrete,brick}_detail.jpg + surface_textures.json
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from make_tree_textures import periodic_noise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "assets" / "generated"
N = 1024


def to_lin(s):
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def concrete(rng):
    tile, slab = 3.0, 1.5
    ppm = N / tile
    u = (np.arange(N) + 0.5) / ppm
    U, V = np.meshgrid(u, u)          # U along the walk (columns), V across (rows)
    # joints: distance to the nearest slab line, a soft groove ~1 cm wide with darker dirt in it
    du = np.abs((U + slab / 2) % slab - slab / 2)
    dv = np.abs((V + slab / 2) % slab - slab / 2)
    joint = np.maximum(np.exp(-(du / 0.008) ** 2), 0.45 * np.exp(-(dv / 0.007) ** 2))
    # each slab a slightly different tone (poured on different days)
    si, sj = (U // slab).astype(int), (V // slab).astype(int)
    tones = 1 + 0.035 * rng.standard_normal((int(tile / slab), int(tile / slab)))
    tone = tones[sj % tones.shape[0], si % tones.shape[1]]
    grain = 0.05 * periodic_noise(N, 0.35, 0.35, rng) + 0.03 * periodic_noise(N, 0.08, 0.08, rng)
    stains = np.clip(periodic_noise(N, 0.004, 0.004, rng) - 1.2, 0, None) * 0.12
    tex = 0.62 * tone * (1 + grain) * (1 - stains) * (1 - 0.55 * joint)
    # the slab edges are a touch darker (worn into a slight bevel that holds dirt)
    edge = np.exp(-(np.minimum(du, dv * 1.0) / 0.03) ** 2)
    tex *= 1 - 0.06 * edge
    return np.clip(tex, 0, 1)


def brick(rng):
    tile = 1.6
    ppm = N / tile
    L, W, gap = 0.20, 0.10, 0.006
    c = (np.arange(N) + 0.5) / ppm
    U, V = np.meshgrid(c, c)
    row = (V // W).astype(int)
    shift = (row % 2) * (L / 2)
    col = ((U + shift) // L).astype(int)
    fu = (U + shift) % L
    fv = V % W
    du = np.minimum(fu, L - fu)
    dv = np.minimum(fv, W - fv)
    d = np.minimum(du, dv)
    joint = 1 - np.clip((d - gap / 2) / 0.004, 0, 1)            # sand joint, a soft 4 mm shoulder
    nr, nc = int(round(tile / W)), int(round(tile / L))   # whole pavers per tile, so tones wrap at the seam
    tones = 1 + 0.09 * rng.standard_normal((nr, nc))
    tone = tones[row % nr, col % nc]
    face = 1 + 0.05 * (1 - np.exp(-(d / 0.02) ** 2))           # worn, lighter middle of each face
    grain = 0.05 * periodic_noise(N, 0.3, 0.3, rng)
    tex = 0.5 * tone * face * (1 + grain)
    tex = tex * (1 - joint) + 0.38 * joint * (1 + 0.1 * grain)   # sand is a bit darker than the faces
    return np.clip(tex, 0, 1)


def main():
    rng = np.random.default_rng(3)
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, fn, size in (("concrete", concrete, 3.0), ("brick", brick, 1.6)):
        t = fn(rng)
        # seamless check: wrap-around jump no bigger than the steps inside
        assert np.abs(t[:, 0] - t[:, -1]).mean() < 3 * np.abs(np.diff(t, axis=1)).mean() + 1e-3, name
        Image.fromarray((t * 255).astype(np.uint8)).save(OUT / f"{name}_detail.jpg", quality=90)
        mean = float(to_lin(np.asarray(Image.open(OUT / f"{name}_detail.jpg"), dtype=np.float32) / 255).mean())
        info[name] = {"file": f"{name}_detail.jpg", "size_m": size, "mean": round(mean, 4)}
        print(name, info[name])
    (OUT / "surface_textures.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
