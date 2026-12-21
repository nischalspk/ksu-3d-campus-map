"""Take the haze and blue cast out of the NAIP layers before they go on the ground.

NAIP over Kentucky comes out hazy: the darkest pixels still have ~0.34 blue and blue is the brightest
channel on average, so the drape rendered teal and flat. Per channel we set the black point to the
0.3rd percentile and the white point to the 99.7th (pure black/white no-data pixels ignored), then a
gentle gamma and a warm white balance, so shadows go neutral-dark and grass goes green-yellow.
Writes <layer>_graded.jpg next to each layer; build_scene uses it when present.

  python scripts/grade_imagery.py
"""
import json
import numpy as np
from PIL import Image
from common import DATA

Image.MAX_IMAGE_PIXELS = None
IMG = DATA / "imagery"
GAMMA = 0.92           # <1 lifts mids a little after the black point drops
WARM = (1.04, 1.0, 0.90)


def grade(a, lo, hi):
    out = (a - lo) / (hi - lo)
    out = np.clip(out, 0, 1) ** GAMMA * np.array(WARM, np.float32)
    return np.clip(out, 0, 1)


def main():
    for layer in ("coarse", "medium", "sharp"):
        src = IMG / f"{layer}.jpg"
        if not src.exists():
            continue
        a = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255
        flat = a.reshape(-1, 3)[::7]
        ok = (flat.sum(1) > 0.03) & (flat.sum(1) < 2.95)
        lo = np.percentile(flat[ok], 0.3, axis=0)
        hi = np.percentile(flat[ok], 99.7, axis=0)
        out = np.empty_like(a)
        for r in range(0, a.shape[0], 1000):  # in strips to keep memory down
            out[r:r + 1000] = grade(a[r:r + 1000], lo, hi)
        Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(IMG / f"{layer}_graded.jpg", quality=93)
        meta = json.loads((IMG / f"{layer}.json").read_text())
        (IMG / f"{layer}_graded.json").write_text(json.dumps({**meta, "graded": {
            "black": lo.round(3).tolist(), "white": hi.round(3).tolist(), "gamma": GAMMA, "warm": WARM}}, indent=1))
        m = out.reshape(-1, 3)[::7][ok].mean(0)
        print(f"{layer}: black {lo.round(3)}, white {hi.round(3)} -> mean RGB {m.round(3)}")
        assert m[2] < m[1], f"{layer}: still blue after grading"


if __name__ == "__main__":
    main()
