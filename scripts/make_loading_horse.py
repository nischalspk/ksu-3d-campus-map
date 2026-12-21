"""Loading screen: an original Thoroughbred in green, gold and charcoal, as a strip of frames.

    python scripts/make_loading_horse.py   ->  web/horse.svg

The page slides the strip one frame at a time with a CSS transform, so the horse keeps running while the
3D map is still loading. The stride is the classic 8-drawing hand-animation gallop (0.7 s), with the leg,
head, mane and tail positions of each drawing listed below; the shapes are our own, not the university's logo.
"""
import math
from pathlib import Path

VIEW = (56, 30, 564, 382)                      # x, y, width, height of one frame; the horse faces left
BODY, FAR, HOOF, SHINE = "#35302a", "#665f54", "#191714", "#736c62"
GREEN, GREEN_HI, GOLD = "#0f6b3a", "#1d8a50", "#ffd21a"
OUT = Path(__file__).resolve().parent.parent / "web" / "horse.svg"

# one entry per drawing. Legs: elbow or stifle, knee or hock, fetlock, hoof.
# FA / HA are the near legs, FB / HB the far ones.
FA = [[(180,235),(145,265),(112,318),(87,345)], [(208,262),(194,325),(171,375),(157,397)], [(227,258),(220,325),(219,378),(208,399)],
      [(212,265),(263,325),(308,360),(338,372)], [(245,262),(275,309),(320,313),(351,320)], [(196,262),(184,311),(232,336),(270,342)],
      [(192,255),(162,291),(185,345),(209,367)], [(173,241),(128,229),(98,281),(90,309)]]
FB = [[(182,252),(150,285),(148,308),(167,330)], [(191,245),(131,258),(114,298),(116,335)], [(182,250),(162,300),(134,352),(113,380)],
      [(198,258),(183,320),(163,378),(148,400)], [(215,262),(232,336),(232,369),(221,392)], [(226,272),(261,336),(291,375),(321,391)],
      [(222,261),(227,326),(280,322),(316,311)], [(178,256),(120,292),(206,306),(256,321)]]
HA = [[(375,250),(372,298),(345,375),(316,398)], [(401,265),(414,312),(384,372),(361,395)], [(402,250),(482,275),(497,345),(512,372)],
      [(420,250),(453,275),(453,310),(473,326)], [(408,262),(381,316),(386,345),(390,364)], [(386,261),(386,306),(336,346),(321,368)],
      [(402,251),(427,286),(372,301),(324,296)], [(358,251),(368,301),(318,351),(301,369)]]
HB = [[(425,260),(462,305),(466,385),(456,402)], [(441,250),(481,290),(518,343),(536,355)], [(422,245),(482,246),(527,305),(547,321)],
      [(430,240),(473,252),(508,295),(537,329)], [(440,255),(465,283),(470,351),(487,374)], [(416,261),(431,277),(396,336),(391,369)],
      [(377,251),(367,306),(322,356),(303,379)], [(408,256),(418,311),(368,379),(353,396)]]
HEAD = [(0,0), (-9,31), (-15,34), (-11,33), (2,17), (-8,23), (7,4), (5,-27)]    # head, from the first drawing
BOB = [0, -2, -4, -4, 3, 3, 6, -9]                                             # body up and down
MANE = [(295,62), (278,90), (272,101), (280,133), (290,85), (272,74), (300,115), (286,129)]   # tip
TAIL = [((505,148),(598,125)), ((508,140),(603,155)), ((500,134),(588,171)), ((500,127),(590,140)),   # middle, tip
        ((508,140),(582,151)), ((502,150),(566,161)), ((505,166),(580,183)), ((505,150),(595,164))]


def path(pts, fill, tension=1 / 6, sharp=()):
    """Closed smooth path through the points; corners listed in `sharp` stay pointed."""
    n = len(pts)
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(n):
        p0, p1, p2, p3 = (pts[(i + k) % n] for k in (-1, 0, 1, 2))
        t1 = 0 if i in sharp else tension
        t2 = 0 if (i + 1) % n in sharp else tension
        c1 = (p1[0] + (p2[0] - p0[0]) * t1, p1[1] + (p2[1] - p0[1]) * t1)
        c2 = (p2[0] - (p3[0] - p1[0]) * t2, p2[1] - (p3[1] - p1[1]) * t2)
        d += f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return f'<path d="{d}Z" fill="{fill}"/>'


def poly(pts, fill):
    return f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{fill}"/>'


def leg(kind, joints, root, fill):
    widths = (50, 29, 15, 10, 9) if kind == "fore" else (66, 38, 18, 11, 10)
    pts = [root] + joints[:-1]                  # down to the fetlock; the last point is the hoof
    pts.append(joints[-1])
    out = []
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        d = math.dist(a, b) or 1
        nx, ny = -(b[1] - a[1]) / d, (b[0] - a[0]) / d
        wa, wb = widths[i] / 2, widths[i + 1] / 2
        out.append(poly([(a[0] + nx * wa, a[1] + ny * wa), (b[0] + nx * wb, b[1] + ny * wb),
                         (b[0] - nx * wb, b[1] - ny * wb), (a[0] - nx * wa, a[1] - ny * wa)], fill))
        if i < len(pts) - 2:
            out.append(f'<circle cx="{b[0]:.1f}" cy="{b[1]:.1f}" r="{wb * (1.1 if i in (1, 2) else 1):.1f}" fill="{fill}"/>')
    # hoof: a small wedge that follows the pastern
    (ax, ay), (bx, by) = pts[-2], pts[-1]
    d = math.dist((ax, ay), (bx, by)) or 1
    ux, uy = (bx - ax) / d, (by - ay) / d
    nx, ny = -uy, ux
    out.append(poly([(bx - ux * 9 + nx * 6, by - uy * 9 + ny * 6), (bx - ux * 9 - nx * 6, by - uy * 9 - ny * 6),
                     (bx + ux * 5 - nx * 10, by + uy * 5 - ny * 10), (bx + ux * 5 + nx * 10, by + uy * 5 + ny * 10)], HOOF))
    return "".join(out)


def frame(i):
    hx, hy = HEAD[i]
    bob = BOB[i]
    body = lambda x, y: (x, y + bob)
    head = lambda x, y: (x + hx, y + hy)
    neck = lambda x, y, w: (x + hx * w, y + hy * w + bob * (1 - w))      # w: how much the point goes with the head

    far = leg("fore", FB[i], body(212, 205), FAR), leg("hind", HB[i], body(408, 200), FAR)
    near = leg("fore", FA[i], body(218, 210), BODY), leg("hind", HA[i], body(398, 205), BODY)
    s = list(far)

    # tail, streaming back from the croup: charcoal underneath, green over it, a gold streak
    (mx, my), (tx, ty) = TAIL[i]
    r = body(428, 168)
    s.append(path([body(420, 156), (mx - 4, my - 10), (tx - 22, ty - 2), (tx, ty - 12), (tx - 26, ty + 16),
                   (mx + 4, my + 22), body(434, 188)], GREEN, sharp=(3,)))
    s.append(path([r, (mx - 6, my - 1), (tx - 26, ty + 5), (tx - 8, ty - 3), (tx - 34, ty + 9), (mx, my + 9), body(432, 180)],
                  GOLD, sharp=(3,)))

    # body, neck and head
    s.append(path([body(186, 226), body(216, 258), body(262, 262), body(316, 255), body(368, 240), body(410, 258),
                   body(446, 232), body(454, 196), body(436, 160), body(396, 146), body(340, 156), body(284, 160),
                   neck(246, 146, 0.12), neck(198, 118, 0.55), head(140, 90), head(120, 88), neck(150, 140, 0.75),
                   neck(176, 176, 0.35)], BODY))
    s.append(poly([head(112, 92), head(104, 66), head(126, 86)], FAR))                       # far ear
    s.append(path([head(*p) for p in ((118, 84), (138, 92), (152, 116), (136, 138), (116, 142), (102, 166), (90, 171),
                                      (79, 163), (80, 150), (96, 122), (104, 98))], BODY, 0.14))
    s.append(poly([head(120, 88), head(126, 60), head(140, 90)], BODY))                      # near ear
    s.append(poly([head(108, 104), head(121, 102), head(114, 111)], "#ffffff"))              # eye
    s.append(poly([head(84, 154), head(91, 151), head(90, 160)], SHINE))                     # nostril
    s.append(path([head(*p) for p in ((101, 108), (87, 145), (91, 147), (108, 112))], SHINE))
    s += list(near)
    s.append(path([body(*p) for p in ((208, 226), (232, 196), (242, 208), (222, 238))], SHINE))   # shoulder
    s.append(path([body(*p) for p in ((402, 172), (430, 176), (444, 196), (418, 186))], SHINE))   # haunch

    # mane: one long wave from the forelock, ending in a point; green with gold inside and a lighter crest
    tx, ty = MANE[i]
    crest, root = head(130, 84), neck(236, 140, 0.15)
    top = lambda u, lift: (crest[0] + (tx - crest[0]) * u, crest[1] + (ty - crest[1]) * u - lift)
    s.append(path([head(108, 90), head(134, 74), top(0.45, 24), top(0.78, 8), (tx, ty), (tx - 14, ty + 28),
                   (tx - 46, ty + 40), neck(222, 134, 0.3), root, neck(196, 116, 0.6), head(134, 94)], GREEN, sharp=(4,)))
    s.append(path([head(136, 84), top(0.42, 8), top(0.76, -6), (tx - 8, ty + 6), (tx - 40, ty + 24), neck(214, 124, 0.35),
                   neck(184, 108, 0.65)], GOLD, sharp=(3,)))
    s.append(path([head(114, 87), head(138, 76), top(0.4, 22), top(0.72, 10), top(0.4, 11), head(136, 87)], GREEN_HI, sharp=(3,)))
    return "".join(s)


def main():
    x, y, w, h = VIEW
    n = len(FA)
    cells = "".join(f'<svg x="{i * w}" width="{w}" height="{h}" viewBox="{x} {y} {w} {h}">{frame(i)}</svg>' for i in range(n))
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * n}" height="{h}" viewBox="0 0 {w * n} {h}">{cells}</svg>'
    OUT.write_text(svg, encoding="utf-8")
    print(f"{OUT.name}: {n} frames, {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
