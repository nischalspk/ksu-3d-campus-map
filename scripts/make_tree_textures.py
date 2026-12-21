"""Generate tree textures for the browser map: oak bark and oak / maple leaf branchlets.

Nothing is downloaded: every texture is drawn here, so there is no license to track.

Bark (bark_oak_diff.jpg, bark_oak_nor_gl.jpg, 1024 px, one tile ~0.9 m square, seamless):
  vertical plates split by dark furrows and the odd cross-crack, a little grey-green lichen.
  The noise is filtered white noise through an FFT, which repeats at the edges by construction.
  Normal map in the OpenGL convention (green = up the texture), as three.js expects.

Leaves ({oak,maple}_leaves_diff.jpg + _alpha.png, 2048 x 1024): two branchlet variants side by side
  (the viewer picks a half per card). Each is a twig with side twigs and ~30 summer leaves:
  oak = lobed (white-oak style), dark glossy green; maple = five pointed lobes, lighter green.
  Drawn at 2x and reduced, with color spread under the transparent areas so leaf edges don't pick up
  a dark fringe when mipmapped.

Run: python make_tree_textures.py   (writes data/assets/generated/)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "assets" / "generated"


# ---------- bark ------------------------------------------------------------------------------------
def periodic_noise(n, ax, ay, rng):
    """Seamless noise, unit std; ax/ay = spread of kept frequencies across / along (cycles per px)."""
    f = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(f, f)
    filt = np.exp(-(fx / ax) ** 2 - (fy / ay) ** 2)
    z = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * filt))
    return z / z.std()


def make_bark(n=1024, seed=11):
    rng = np.random.default_rng(seed)
    # ridged: the plate field's distance from zero, so furrows are sharp V's where it crosses zero and
    # the plates between them are rounded, long and vertical (stretched ~12:1)
    plates = periodic_noise(n, 0.03, 0.0025, rng) + periodic_noise(n, 0.012, 0.012, rng) * 0.2
    ridge = np.clip(np.abs(plates), 0, 1.3) / 1.3
    ridge = ridge ** 0.55
    # short, broad cross-cracks that break a plate into blocks, only on the plates
    crack_band = np.exp(-(periodic_noise(n, 0.006, 0.05, rng) / 0.22) ** 2)
    crack_on = np.clip((periodic_noise(n, 0.02, 0.008, rng) - 0.7) / 0.5, 0, 1)
    cracks = crack_band * crack_on
    fine = sum(periodic_noise(n, 0.06 * 2 ** k, 0.025 * 2 ** k, rng) * 0.5 ** k for k in range(3))
    h = ridge * (1 - 0.25 * cracks) + 0.045 * fine
    h = (h - h.min()) / (h.max() - h.min())

    lichen = np.clip((periodic_noise(n, 0.008, 0.008, rng) - 1.1) / 0.6, 0, 1) * np.clip(h - 0.5, 0, 1) * 2
    plate_col = np.array([0.41, 0.36, 0.31])
    furrow_col = np.array([0.09, 0.07, 0.055])
    tone = (0.93 + 0.07 * periodic_noise(n, 0.03, 0.003, rng)[..., None])
    col = furrow_col + (plate_col - furrow_col) * (h[..., None] ** 1.3) * tone
    col = col * (1 - 0.35 * lichen[..., None]) + np.array([0.50, 0.52, 0.42]) * 0.35 * lichen[..., None]
    col *= (1 + 0.05 * fine[..., None])
    diff = Image.fromarray((np.clip(col, 0, 1) ** (1 / 1.0) * 255).astype(np.uint8))

    k = 6.0   # relief strength, in texture-height units per pixel
    dcol = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2
    drow = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
    nrm = np.dstack([-dcol * k, drow * k, np.ones_like(h)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    nor = Image.fromarray(((nrm * 0.5 + 0.5) * 255).astype(np.uint8))
    return diff, nor, h


# ---------- leaves ----------------------------------------------------------------------------------
def oak_outline(m=220, lobes=3.6, shift=0.0):
    """Lobed oak leaf in leaf space: x 0 (stalk) -> 1 (tip), y across. Rounded lobes, deep sinuses."""
    x = np.linspace(0, 1, m)
    env = (x ** 0.7) * (1 - x) ** 0.5
    env /= env.max()
    top = env * 0.33 * (0.26 + 0.74 * np.abs(np.sin(np.pi * lobes * x + shift)) ** 0.7)
    bot = env * 0.33 * (0.26 + 0.74 * np.abs(np.sin(np.pi * lobes * x + shift + 1.3)) ** 0.7)
    pts = list(zip(x, top)) + list(zip(x[::-1], -bot[::-1]))
    veins = [((0, 0), (1, 0))]
    for k in range(int(lobes)):
        xk = (k + 0.5) / lobes
        if 0.12 < xk < 0.92:
            veins.append(((xk * 0.75, 0), (xk, 0.28 * env[int(xk * (m - 1))])))
            veins.append(((xk * 0.8, 0), (min(1, xk + 0.05), -0.28 * env[int(min(1, xk + 0.05) * (m - 1))])))
    return pts, veins


def maple_outline(m=360, rng=None):
    """Five-lobed maple leaf; polar about the stalk point, 0 rad = toward the tip. Width ~1."""
    lobes = [(0.0, 1.0), (0.9, 0.86), (-0.9, 0.86), (1.75, 0.5), (-1.75, 0.5)]
    phi = np.linspace(-np.pi, np.pi, m)
    r = 0.16 + sum(a * 0.36 * np.exp(-((phi - c) / 0.32) ** 2) for c, a in lobes)
    r += 0.10 * sum(a * np.exp(-((phi - c) / 0.75) ** 2) for c, a in lobes)
    r *= 1 + 0.06 * np.abs(np.sin(phi * 13))                  # teeth
    r[np.abs(phi) > 2.6] *= 0.75                               # the notch where the stalk joins
    cx = 0.10                                                  # the blade sits a little past the stalk end
    pts = [(cx + ri * np.cos(p), ri * np.sin(p)) for p, ri in zip(phi, r)]
    veins = [((cx, 0), (cx + 0.9 * a * 0.46 * np.cos(c) * 1.0 + 0.1 * np.cos(c), 0.9 * a * 0.46 * np.sin(c) + 0.1 * np.sin(c)))
             for c, a in lobes]
    return pts, veins


def draw_branchlet(species, size, seed):
    """One square branchlet at `size` px: RGB float array + alpha (0..1)."""
    rng = np.random.default_rng(seed)
    S = size
    col = np.zeros((S, S, 3))
    alpha = np.zeros((S, S))
    twig_rgb = np.array([0.36, 0.30, 0.22]) if species == "oak" else np.array([0.42, 0.28, 0.22])
    base_rgb = np.array([0.20, 0.30, 0.10]) if species == "oak" else np.array([0.30, 0.43, 0.14])

    def paint(mask_img, rgb):
        m = np.asarray(mask_img, dtype=np.float32) / 255
        col[:] = col * (1 - m[..., None]) + rgb * m[..., None]
        alpha[:] = np.maximum(alpha, m)

    # twigs: a main twig across the square and two or three side twigs
    def curve(p0, p1, bend, k=24):
        t = np.linspace(0, 1, k)[:, None]
        mid = (p0 + p1) / 2 + bend * np.array([-(p1 - p0)[1], (p1 - p0)[0]])
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1
    # the main twig runs across the middle and stops short of the edge, so the leaves at its tip fit;
    # side twigs go alternately up and down, so the leaves fill the square evenly
    main = curve(np.array([0.03, 0.55]), np.array([0.78, 0.47]), rng.uniform(-0.08, 0.08))
    twigs = [(main, 0.016, 0.006)]
    side = rng.choice([-1, 1])
    for t0 in (0.3, 0.5, 0.68):
        p0 = main[int(t0 * (len(main) - 1))]
        ang = side * rng.uniform(0.7, 1.0) + np.arctan2(*(main[-1] - main[0])[::-1])
        side = -side
        L = rng.uniform(0.22, 0.3)
        p1 = np.clip(p0 + L * np.array([np.cos(ang), np.sin(ang)]), 0.16, 0.84)
        twigs.append((curve(p0, p1, rng.uniform(-0.15, 0.15)), 0.009, 0.004))
    leaves = []   # (stalk point, direction angle, length)
    for pts, w0, w1 in twigs:
        im = Image.new("L", (S, S), 0)
        d = ImageDraw.Draw(im)
        for i in range(len(pts) - 1):
            w = w0 + (w1 - w0) * i / (len(pts) - 1)
            d.line([tuple(pts[i] * S), tuple(pts[i + 1] * S)], fill=255, width=max(1, int(w * S)))
        paint(im, twig_rgb)
        heading = np.arctan2(*(pts[-1] - pts[0])[::-1])
        n_l = len(pts) // 3
        for j, i in enumerate(np.linspace(3, len(pts) - 2, n_l).astype(int)):
            side = 1 if j % 2 else -1
            leaves.append((pts[i], heading + side * rng.uniform(0.6, 1.1), rng.uniform(0.15, 0.2)))
        leaves.append((pts[-1], heading + rng.uniform(-0.3, 0.3), rng.uniform(0.17, 0.21)))   # tip leaf

    for (p, ang, L) in leaves:
        if species == "oak":
            outline, veins = oak_outline(lobes=rng.uniform(3.2, 4.2), shift=rng.uniform(0, 1))
            stalk = 0.06
        else:
            outline, veins = maple_outline()
            stalk = 0.35
            L *= 0.85
        ca, sa = np.cos(ang), np.sin(ang)
        tilt = rng.uniform(0.75, 1.0)                           # leaves seen a little edge-on are narrower
        def to_px(q, shift=stalk):
            x, y = q[0] + shift, q[1] * tilt
            return ((p[0] + (x * ca - y * sa) * L) * S, (p[1] + (x * sa + y * ca) * L) * S)
        poly = [to_px(q) for q in outline]
        im = Image.new("L", (S, S), 0)
        d = ImageDraw.Draw(im)
        d.line([to_px((0, 0), 0), to_px((0, 0))], fill=255, width=max(1, int(0.004 * S)))   # leaf stalk
        paint(im, twig_rgb * 1.2)
        im = Image.new("L", (S, S), 0)
        ImageDraw.Draw(im).polygon(poly, fill=255)
        m = np.asarray(im, dtype=np.float32) / 255
        # leaf color: its own shade of green, lighter along one half (the leaf folds a little along the
        # midrib and catches the light on one side), light veins, faint mottling
        rgb = base_rgb * rng.uniform(0.85, 1.15) * np.array([rng.uniform(0.92, 1.12), 1, rng.uniform(0.85, 1.05)])
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        yy, xx = np.mgrid[y0:y1, x0:x1]
        u = ((xx / S - p[0]) * ca + (yy / S - p[1]) * sa) / L
        v = (-(xx / S - p[0]) * sa + (yy / S - p[1]) * ca) / L
        shade = np.where(v > 0, 1.06, 0.9) * (0.92 + 0.1 * np.clip(u, 0, 1.4))
        shade *= 1 + 0.05 * rng.standard_normal(shade.shape).clip(-2, 2)
        vim = Image.new("L", (S, S), 0)
        vd = ImageDraw.Draw(vim)
        for a, b in veins:
            vd.line([to_px(a), to_px(b)], fill=255, width=max(1, int(0.0035 * S)))
        vein = np.asarray(vim, dtype=np.float32)[y0:y1, x0:x1] / 255
        leaf = rgb * shade[..., None] * (1 + 0.28 * vein[..., None])
        mm = m[y0:y1, x0:x1, None]
        col[y0:y1, x0:x1] = col[y0:y1, x0:x1] * (1 - mm) + leaf * mm
        alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], mm[..., 0])
    return col, alpha


def make_leaves(species, seed):
    S = 2048   # drawn at 2x, reduced to 1024 per variant
    halves = [draw_branchlet(species, S, seed + k) for k in range(2)]
    col = np.concatenate([h[0] for h in halves], axis=1)
    alpha = np.concatenate([h[1] for h in halves], axis=1)
    # spread leaf color under the transparent parts (blurred color / blurred coverage), so mipmaps
    # and the reduction don't drag black into the leaf edges
    a_img = Image.fromarray((alpha * 255).astype(np.uint8))
    pre = Image.fromarray((np.clip(col * alpha[..., None], 0, 1) * 255).astype(np.uint8))
    blur_c = np.asarray(pre.filter(ImageFilter.GaussianBlur(24)), dtype=np.float32) / 255
    blur_a = np.asarray(a_img.filter(ImageFilter.GaussianBlur(24)), dtype=np.float32)[..., None] / 255
    fill = blur_c / np.maximum(blur_a, 1e-3)
    fill = np.where(blur_a > 1e-3, fill, col[alpha > 0.5].mean(axis=0))
    col = col * alpha[..., None] + fill * (1 - alpha[..., None])
    diff = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).resize((2048, 1024), Image.LANCZOS)
    alp = a_img.resize((2048, 1024), Image.LANCZOS)
    return diff, alp, float(alpha.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    diff, nor, h = make_bark()
    diff.save(OUT / "bark_oak_diff.jpg", quality=90)
    nor.save(OUT / "bark_oak_nor_gl.jpg", quality=92)
    # seamless check: the jump across the tile edge is no bigger than inside the tile
    edge = np.abs(h[:, 0] - h[:, -1]).mean(); inner = np.abs(np.diff(h, axis=1)).mean()
    print(f"bark: mean color {np.asarray(diff).reshape(-1, 3).mean(0).round(1)}, edge jump {edge:.4f} vs inner {inner:.4f}")
    assert edge < inner * 2.0, "bark does not tile"
    for sp, seed in (("oak", 5), ("maple", 9)):
        d, a, cover = make_leaves(sp, seed)
        d.save(OUT / f"{sp}_leaves_diff.jpg", quality=90)
        a.save(OUT / f"{sp}_leaves_alpha.png")
        print(f"{sp}: leaf cover {cover:.0%}, mean leaf color {np.asarray(d)[np.asarray(a) > 128].mean(0).round(1)}")
        assert 0.25 < cover < 0.8, "branchlet too sparse or too full"


if __name__ == "__main__":
    main()
