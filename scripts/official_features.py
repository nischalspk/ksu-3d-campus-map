"""Grounds and small structures shown on the official KSU map (map.kysu.edu, id 2152).

Outlines only, traced by hand; none of the university's artwork is copied. Each view below is a
screenshot of the official map at a known place and scale (fitted against OpenStreetMap roads), and
points are written as positions on that screenshot enlarged 2x with its top 63 px cut off.
Accuracy is about 3 m.

    python scripts/official_features.py   ->  data/official/features.json
"""
import json
import math

import numpy as np

from common import DATA

# view: (east of left edge, north of top edge, metres per screenshot pixel), local metres
VIEWS = {
    "north": (-377, 563, 0.752), "south_main": (-188, -20, 0.756), "halls": (192, -44, 0.376),
    "stadium": (166, -752, 0.38), "tennis": (402, -947, 0.376), "track": (356, -790, 0.372),
    "baseball": (110, -754, 0.376), "spring": (365, -333, 0.376), "entrance": (-455, 65, 0.376),
}
areas, lines, solids, texts = [], [], [], []


def view(name):
    x0, y0, s = VIEWS[name]

    def pt(p):
        return [round(x0 + p[0] / 2 * s, 1), round(y0 - (p[1] + 126) / 2 * s, 1)]

    def area(kind, *rings):
        areas.append({"k": kind, "r": [[pt(p) for p in r] for r in rings]})

    def line(kind, pts, w, closed=False):
        q = [pt(p) for p in pts]
        lines.append({"k": kind, "p": q + q[:1] if closed else q, "w": w})

    def solid(kind, pts, h, z0=0.0):
        solids.append({"k": kind, "p": [pt(p) for p in pts], "h": h, "z0": z0})

    def text(t, a, b, size):
        texts.append({"t": t, "a": pt(a), "b": pt(b), "h": size})

    return pt, area, line, solid, text


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def circle(c, r, n=20, a0=0.0, a1=360.0):
    return [(c[0] + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             c[1] + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def yard_lines(line, a0, b0, a1, b1, n, w=0.35):
    """n+1 lines across a field whose two ends are a0-b0 and a1-b1."""
    for i in range(n + 1):
        line("line", [lerp(a0, a1, i / n), lerp(b0, b1, i / n)], w)


# ---------- Alumni Stadium ------------------------------------------------------------------
pt, area, line, solid, text = view("stadium")
# the field in its own frame: s runs from the north-west end to the south-east end, t from the west sideline to the east
FA, FB, FC, FD = (np.array(pt(p)) for p in ((603, 355), (797, 182), (1190, 612), (998, 788)))


def fp(s_, t):
    q = (FA + (FD - FA) * s_) * (1 - t) + (FB + (FC - FB) * s_) * t
    return [round(float(q[0]), 2), round(float(q[1]), 2)]


def ground_area(kind, *pts):
    areas.append({"k": kind, "r": [[[round(float(a), 2), round(float(b), 2)] for a, b in pts]]})


def ground_line(kind, a, b, w):
    lines.append({"k": kind, "p": [a, b], "w": w})


def box(kind, s0, s1, t0, t1):
    ground_area(kind, fp(s0, t0), fp(s0, t1), fp(s1, t1), fp(s1, t0))


box("turfDark2", -0.045, 1.045, -0.17, 1.17)                        # the green apron round the field
box("turf", 0.0, 1.0, 0.0, 1.0)
box("turfDark", 0.004, 1 / 12, 0.008, 0.992)                        # end zones
box("turfDark", 11 / 12, 0.996, 0.008, 0.992)
for i in range(21):                                                 # every five yards
    s_ = (10 + 5 * i) / 120
    ground_line("line", fp(s_, 0), fp(s_, 1), 0.3)
for i in range(1, 100):                                             # hash marks
    s_ = (10 + i) / 120
    for t in (0.015, 0.37, 0.63, 0.985):
        ground_line("line", fp(s_, t - 0.011), fp(s_, t + 0.011), 0.14)
for a_, b_ in (((0, 0), (0, 1)), ((1, 0), (1, 1)), ((0, 0), (1, 0)), ((0, 1), (1, 1))):
    ground_line("line", fp(*a_), fp(*b_), 0.7)
for t, out in ((-0.075, -0.135), (1.075, 1.135)):                   # team areas behind each sideline
    ground_line("line", fp(0.29, t), fp(0.71, t), 1.5)
    ground_line("line", fp(0.22, out), fp(0.78, out), 0.3)
    ground_line("line", fp(0.22, out), fp(0.29, t), 0.3)
    ground_line("line", fp(0.78, out), fp(0.71, t), 0.3)
for yd in range(10, 100, 10):                                       # the yard numbers, read from each sideline
    s_, label = (10 + yd) / 120, str(min(yd, 100 - yd))
    for t, step in ((0.17, 1), (0.83, -1)):
        a_, b_ = np.array(fp(s_ - 0.018 * step, t)), np.array(fp(s_ + 0.018 * step, t))
        texts.append({"t": label, "a": a_.tolist(), "b": b_.tolist(), "h": 3.4, "c": "#e9ece4"})
text("KENTUCKY STATE", (634, 374), (813, 214), 8.0)
text("THOROBREDS", (1168, 598), (977, 766), 8.0)
# midfield: a plain horse head of our own drawing (not the university's mark)
C_ = np.array(fp(0.5, 0.5))
U = (FD - FA) / np.linalg.norm(FD - FA)                              # toward the south-east end
V = np.array([U[1], -U[0]]) if np.dot([U[1], -U[0]], FB - FA) < 0 else np.array([-U[1], U[0]])


def horse(kind, pts):
    ground_area(kind, *[C_ + (U * u + V * v) * 1.4 for u, v in pts])


horse("gold", [(-4.6, -1.0), (-1.2, -3.6), (2.0, -3.4), (4.6, -0.4), (1.6, -1.4), (-0.6, -0.8), (-2.2, 0.4)])
horse("line", [(-2.6, 0.2), (-0.4, -1.4), (2.0, -1.6), (4.2, 0.6), (2.6, 3.6), (1.2, 3.8), (1.4, 1.8), (-1.0, 1.4)])

# the parking lot east of the field, with its stalls
LOT = [(336.7, -808.0), (353.0, -793.0), (367.0, -794.0), (428.0, -864.0), (431.0, -891.0), (414.0, -893.0),
       (399.0, -880.0), (398.0, -872.0)]
ground_area("court", *LOT)
along = (FD - FA) / np.linalg.norm(FD - FA)
across = (FB - FA) / np.linalg.norm(FB - FA)
start = np.array((357.0, -798.0))
for row, (off, length) in enumerate(((0.0, 84.0), (13.0, 70.0), (18.0, 66.0))):
    base = start + across * (off - 6.0) + along * (4.0 if row else 0.0)
    for d in np.arange(0.0, length, 2.9):
        a_ = base + along * d
        ground_line("line", a_.round(2).tolist(), (a_ + across * 5.0).round(2).tolist(), 0.16)
# paved walks: in front of the Field House, behind it, and at the south end of the stand
ground_area("plaza", (341.0, -950.0), (398.5, -899.0), (402.0, -903.0), (344.5, -954.5))
ground_area("plaza", (360.0, -975.0), (427.0, -915.5), (430.5, -919.5), (363.5, -979.0))
ground_area("plaza", (327.0, -946.0), (340.0, -929.0), (350.0, -944.0), (342.0, -962.0))
# the flag between the field and the Field House
fx, fy = fp(0.93, 1.16)
solids.append({"k": "pole", "p": [[fx - 0.12, fy - 0.12], [fx + 0.12, fy - 0.12], [fx + 0.12, fy + 0.12], [fx - 0.12, fy + 0.12]],
               "h": 11.0, "z0": 0.0})
solids.append({"k": "brick", "p": [[fx + 0.12, fy], [fx + 2.6, fy - 0.2], [fx + 2.6, fy - 0.1], [fx + 0.12, fy + 0.1]],
               "h": 1.6, "z0": 9.3})
solid("tent", [(1025, 285), (1070, 252), (1145, 325), (1100, 368)], 5.5)
solids[-1]["vector"] = True                          # the Stable Club Complex, built in build_meshes.py
solid("board", [(528, 178), (562, 136), (570, 142), (536, 184)], 7.0, 2.5)
for base in ((930, 215), (1158, 478), (492, 512), (634, 714), (801, 880)):
    solid("pole", [(base[0] - 1.5, base[1] - 1.5), (base[0] + 1.5, base[1] - 1.5), (base[0] + 1.5, base[1] + 1.5), (base[0] - 1.5, base[1] + 1.5)], 20.0)
    solid("lamp", [(base[0] - 8, base[1] - 3), (base[0] + 8, base[1] - 3), (base[0] + 8, base[1] + 3), (base[0] - 8, base[1] + 3)], 1.4, 19.0)

# ---------- baseball field, research ponds and tanks ------------------------------------------
pt, area, line, solid, text = view("baseball")
area("turfDark2", [(360, 975), (408, 935), (500, 850), (600, 790), (790, 705), (900, 765), (1050, 890), (1218, 1058),
                   (1100, 1180), (950, 1300), (860, 1370), (787, 1390), (720, 1370), (620, 1300), (500, 1150)])
area("dirt", [(650, 1200), (680, 1150), (730, 1112), (795, 1102), (860, 1110), (905, 1150), (935, 1205), (875, 1265),
              (800, 1352), (772, 1352), (715, 1265)])
area("infield", [(795, 1165), (872, 1245), (793, 1325), (715, 1245)])
area("mound", circle((793, 1258), 14))
area("dirt", circle((787, 1345), 24))
for side in ([(615, 1290), (638, 1275), (690, 1335), (665, 1355)], [(892, 1340), (935, 1302), (953, 1320), (912, 1362)],
             [(665, 1345), (912, 1345), (912, 1366), (665, 1366)]):
    area("dirt", side)
line("line", [(787, 1345), (408, 938)], 0.35)
line("line", [(787, 1345), (1168, 1013)], 0.35)
solid("dugout", [(622, 1322), (642, 1307), (682, 1358), (662, 1372)], 2.4)
solids[-1]["vector"] = True
solid("dugout", [(896, 1362), (940, 1322), (956, 1340), (912, 1382)], 2.4)
solids[-1]["vector"] = True
solid("shed", [(750, 1448), (825, 1448), (825, 1478), (750, 1478)], 3.4)
solids[-1]["vector"] = True
reservoir = [(108, 520), (112, 478), (150, 436), (200, 428), (262, 450), (430, 622), (446, 660), (420, 692), (332, 772),
             (290, 776), (250, 730), (130, 580)]
area("plaza", reservoir)
area("pool", [lerp(p, (250, 575), 0.11) for p in reservoir])

# ---------- Red Barn / Motor Pool yard --------------------------------------------------------------
areas.append({"k": "court", "r": [[[318.0, 152.0], [350.0, 157.0], [358.0, 132.0], [365.0, 106.0], [350.0, 104.0], [322.0, 92.0], [312.0, 118.0]]]})

# ---------- baseball field detail (official map) ------------------------------------------------
def bb_area(kind, *pts):
    areas.append({"k": kind, "r": [[list(map(float, q)) for q in pts]]})


def bb_line(kind, pts, w):
    lines.append({"k": kind, "p": [list(map(float, q)) for q in pts], "w": w})


for x, y in ((277.6, -1010.5), (259.5, -987.6), (239.4, -1008.2)):                     # the bases
    bb_area("line", (x, y - 0.55), (x + 0.55, y), (x, y + 0.55), (x - 0.55, y))
bb_area("line", (257.6, -1014.5), (260.4, -1014.5), (260.4, -1013.9), (257.6, -1013.9))       # pitching rubber
for side in (-1, 1):                                                                   # batters' boxes
    x = 258.0 + side * 1.2
    bb_line("line", [(x - 0.65, -1031.8), (x + 0.65, -1031.8), (x + 0.65, -1029.2), (x - 0.65, -1029.2), (x - 0.65, -1031.8)], 0.2)
bb_area("plaza", (231.2, -1040.8), (238.9, -1036.9), (246.5, -1047.4), (238.9, -1051.9))
bb_line("plaza", [(244.7, -1084.9), (252.4, -1077.4), (261.3, -1075.0), (272.8, -1066.9), (281.7, -1053.4), (288.1, -1042.9)], 3.0)
bb_line("plaza", [(288.1, -1042.9), (306.0, -1022.0), (314.9, -1011.4), (328.9, -993.4), (348.0, -972.4)], 2.6)
bb_area("court", (294.0, -1036.0), (318.0, -1010.0), (336.0, -990.0), (350.0, -1003.0), (318.0, -1043.0), (306.0, -1047.0))
import numpy as np                                                                    # stall lines in that lot
a0, d0 = np.array((303.0, -1034.0)), np.array((0.69, 0.724))
n0 = np.array((d0[1], -d0[0]))
for off, length in ((0.0, 50.0), (13.0, 36.0)):
    for d in np.arange(0.0, length, 2.8):
        q = a0 + d0 * d + n0 * off
        bb_line("line", [q.round(2), (q + n0 * 5.0).round(2)], 0.16)
# center field: our own simple horse head, as at the football field
for kind, pts in (("gold", [(-4.6, -1.0), (-1.2, -3.6), (2.0, -3.4), (4.6, -0.4), (1.6, -1.4), (-0.6, -0.8), (-2.2, 0.4)]),
                  ("line", [(-2.6, 0.2), (-0.4, -1.4), (2.0, -1.6), (4.2, 0.6), (2.6, 3.6), (1.2, 3.8), (1.4, 1.8), (-1.0, 1.4)])):
    bb_area(kind, *[(260.0 + u * 1.5, -968.0 + v * 1.5) for u, v in pts])

# ---------- Aquaculture Research Facility: the research ponds and round tanks ----------------------
def aq(u, v):
    return [round(u * 0.1355 - 40.09, 1), round(-860.1 - v * 0.1485, 1)]


PONDS = (
    # north row, then the short column on the west
    "498,192 586,197 578,318 492,312", "600,201 684,206 676,325 590,320", "697,210 781,215 772,333 688,328",
    "448,323 546,330 538,425 438,418", "434,437 532,443 525,537 425,530", "422,551 520,558 512,652 415,645",
    # the three long columns, north to south
    "570,365 782,385 776,478 562,458", "560,475 770,492 764,587 552,567", "548,585 760,603 754,697 540,678",
    "538,695 752,712 745,808 530,789", "528,808 742,825 735,920 520,903", "517,920 730,938 723,1033 509,1015",
    "507,1035 720,1053 712,1150 500,1133",
    "810,377 1010,393 1003,488 804,472", "802,492 1002,508 996,600 796,586", "793,608 995,624 988,727 786,710",
    "785,728 990,743 982,840 778,823", "775,833 982,850 974,950 767,932", "764,948 967,963 962,1062 756,1045",
    "755,1065 960,1080 952,1178 748,1160",
    "1050,395 1250,408 1242,507 1045,490", "1040,512 1240,525 1232,624 1033,608", "1033,630 1233,643 1225,742 1026,727",
    "1023,750 1225,762 1217,858 1018,843", "1014,862 1216,875 1210,967 1008,952", "1000,970 1210,985 1204,1045 996,1032",
    # south-west: the wide column and the three small ponds beside it
    "298,663 508,680 502,775 290,757", "288,785 500,802 493,897 282,880", "280,903 490,920 484,1015 272,998",
    "270,1015 480,1032 474,1122 265,1105",
    "118,797 256,806 250,882 110,872", "108,890 246,900 240,977 100,968", "100,985 240,996 232,1073 93,1062")
TANKS = ((1010, 110), (1018, 145), (1030, 180), (1055, 95), (1065, 130), (1078, 168), (1090, 205), (1102, 243),
         (1112, 280), (1103, 80), (1115, 115), (1128, 155), (1138, 190), (1150, 228), (1162, 265), (1150, 65),
         (1162, 100), (1173, 140), (1183, 175), (1195, 213), (1207, 250))
for quad in PONDS:
    areas.append({"k": "pool", "r": [[aq(*map(int, q.split(","))) for q in quad.split()]]})
for u, v in TANKS:
    x, y = aq(u, v)
    solids.append({"k": "tank", "p": [[round(q[0], 2), round(q[1], 2)] for q in circle((x, y), 1.9, 10)[:-1]],
                   "h": 1.3, "z0": 0.0})

# ---------- track and field ------------------------------------------------------------------
pt, area, line, solid, text = view("track")
C1, C2 = (877, 630), (472, 1030)           # centres of the two bends
AXIS = math.degrees(math.atan2(C1[1] - C2[1], C1[0] - C2[0]))


def oval(r, n=18):
    return circle(C1, r, n, AXIS - 90, AXIS + 90) + circle(C2, r, n, AXIS + 90, AXIS + 270)


area("turf", oval(158))
area("track", oval(210), oval(158))
area("track", [(472, 1265), (505, 1300), (1142, 683), (1108, 648)])
for r in (160, 170, 180, 190, 200, 209):
    line("line", oval(r), 0.18, closed=True)
for a, b in (((378, 935), (565, 760)), ((398, 1038), (515, 930)), ((580, 1140), (978, 765))):
    line("court", [a, b], 1.5)
area("turfDark2", [(415, 1110), (500, 1005), (532, 1042), (549, 1092), (550, 1140)])
area("court", circle((615, 983), 65))
area("court", circle((718, 922), 22))

# ---------- tennis courts and practice fields -------------------------------------------------
pt, area, line, solid, text = view("tennis")
for f in ([(750, 318), (943, 226), (1148, 662), (955, 752)], [(1008, 236), (1200, 145), (1408, 578), (1213, 670)]):
    area("turf", f)
    line("line", f, 0.5, closed=True)
    yard_lines(line, f[0], f[1], f[3], f[2], 12, 0.25)
for pad in ([(555, 465), (722, 390), (890, 765), (718, 845)], [(385, 660), (560, 588), (645, 772), (470, 850)],
            [(207, 655), (300, 612), (350, 700), (250, 748)]):
    area("court", pad)
    line("line", pad, 0.35, closed=True)
for c in ([(593, 495), (652, 468), (700, 590), (642, 615)], [(665, 458), (718, 438), (770, 550), (718, 575)],
          [(678, 672), (735, 650), (782, 765), (728, 790)], [(752, 640), (805, 618), (855, 730), (800, 755)],
          [(430, 678), (485, 657), (535, 770), (482, 795)], [(500, 645), (553, 625), (608, 742), (555, 765)],
          [(250, 670), (300, 652), (325, 710), (275, 732)]):
    line("line", c, 0.2, closed=True)
    line("line", [lerp(c[0], c[3], 0.5), lerp(c[1], c[2], 0.5)], 0.2)                                  # net
    line("line", [lerp(c[0], c[1], 0.5), lerp(c[3], c[2], 0.5)], 0.12)

# ---------- beside The Halls: basketball, sand volleyball, solar panels -----------------------
pt, area, line, solid, text = view("halls")
area("court", [(1095, 762), (1262, 815), (1215, 960), (1048, 903)])
for c in ([(1103, 778), (1165, 797), (1125, 915), (1062, 895)], [(1182, 803), (1245, 823), (1205, 940), (1142, 920)]):
    line("line", c, 0.25, closed=True)
    line("line", [lerp(c[0], c[3], 0.5), lerp(c[1], c[2], 0.5)], 0.2)
    mid = lerp(lerp(c[0], c[3], 0.5), lerp(c[1], c[2], 0.5), 0.5)
    line("line", circle(mid, 13, 14), 0.2)
sand = [(955, 745), (1015, 757), (988, 865), (928, 852)]
area("dirt", sand)
line("line", sand, 0.2, closed=True)
line("line", [lerp(sand[0], sand[3], 0.5), lerp(sand[1], sand[2], 0.5)], 0.35)
for p in ([(865, 1045), (893, 1040), (903, 1095), (875, 1098)], [(905, 1033), (928, 1028), (938, 1075), (913, 1080)],
          [(1205, 1195), (1222, 1192), (1228, 1222), (1211, 1225)], [(1220, 1166), (1238, 1162), (1255, 1208), (1238, 1212)]):
    solid("panel", p, 0.35, 1.3)
solid("shed", [(1190, 1116), (1216, 1101), (1232, 1126), (1206, 1142)], 3.0)

# ---------- north quad: Yellow Brick Road, plazas, amphitheatre -------------------------------
pt, area, line, solid, text = view("north")
line("gold", [(890, 895), (1105, 1118)], 4.6)
area("plaza", circle((1117, 1131), 24))
area("plaza", [(830, 800), (875, 795), (915, 830), (905, 880), (862, 898), (825, 865)])
for r in (26, 38, 50, 62, 74):
    line("plaza", circle((980, 648), r, 18, -55, 100), 1.3)
area("plaza", circle((980, 648), 15))

# ---------- practice football field south of E Main St ----------------------------------------
pt, area, line, solid, text = view("south_main")
# (positions measured on the unscaled screenshot, so convert to the enlarged convention)
f = [(2 * x, 2 * y - 126) for x, y in ((399, 267), (466, 250), (508, 408), (440, 424))]
area("turf", f)
line("line", f, 0.6, closed=True)
yard_lines(line, f[0], f[1], f[3], f[2], 12, 0.3)

# ---------- campus entrance arch over University Dr, and the Spring House gazebo --------------
# the 3D gate is built by build_meshes (config _extras.gate); these footprints are for the flat basemaps only
for x, y in ((-299.7, -213.8), (-276.1, -207.8)):
    solids.append({"k": "brick", "p": [[x - 1.9, y - 1.7], [x + 1.9, y - 0.8], [x + 1.9, y + 1.7], [x - 1.9, y + 0.8]],
                   "h": 6.8, "z0": 0.0, "vector": True})
solids.append({"k": "iron", "p": [[-297.8, -213.7], [-277.9, -208.7], [-278.0, -208.0], [-297.9, -213.0]], "h": 0.9, "z0": 4.6, "vector": True})
# (the Historic Spring House is built by add_springhouse in build_meshes.py)

out = {"source": "outlines traced from map.kysu.edu (id 2152)", "areas": areas, "lines": lines, "solids": solids, "texts": texts}
(DATA / "official" / "features.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print(f"features: {len(areas)} areas, {len(lines)} lines, {len(solids)} structures, {len(texts)} labels")
