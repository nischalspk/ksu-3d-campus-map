"""Walking-trail pins for the 3D map: the 45 markers of the official KSU map's Walking Trails category
(map.kysu.edu, id 2152, category 87007), read from the live map's own marker positions and converted to local metres.

Trail by position: the 12 pins west of the Exum Center are the Thorobred Trail, the one on East Main Street is the
Crosswalk Tunnel, the rest are the Campus Trail.

    python scripts/make_trail_pins.py  ->  web/data/trail_pins.json
"""
import json

from common import ROOT, load_config, to_local

OFFICIAL = [  # lon, lat
    [-84.853191, 38.198057], [-84.85199, 38.195494], [-84.851475, 38.19374], [-84.85096, 38.196843], [-84.852333, 38.197787],
    [-84.853706, 38.198866], [-84.854565, 38.199541], [-84.85508, 38.200081], [-84.855251, 38.20089], [-84.854908, 38.201564],
    [-84.855423, 38.201969], [-84.85611, 38.202644], [-84.856796, 38.203048], [-84.857311, 38.202778], [-84.856796, 38.202374],
    [-84.856625, 38.202104], [-84.856796, 38.201834], [-84.857311, 38.201564], [-84.856968, 38.201025], [-84.857483, 38.20062],
    [-84.857826, 38.200755], [-84.858513, 38.200485], [-84.859028, 38.200215], [-84.859886, 38.199811], [-84.860058, 38.199136],
    [-84.851646, 38.193065], [-84.852161, 38.192526], [-84.852848, 38.191986], [-84.853535, 38.191446], [-84.853878, 38.191311],
    [-84.854736, 38.191311], [-84.855251, 38.191581], [-84.855423, 38.200215], [-84.860401, 38.199406], [-84.860916, 38.199676],
    [-84.861088, 38.199946], [-84.861088, 38.20062], [-84.860916, 38.201295], [-84.860744, 38.201969], [-84.861774, 38.201564],
    [-84.862976, 38.201025], [-84.864693, 38.200215], [-84.866753, 38.199271], [-84.869156, 38.198866], [-84.871387, 38.198597]]

f = to_local(load_config())
pins = []
for lon, lat in OFFICIAL:
    x, y = (round(v, 1) for v in f(lon, lat))
    trail = "Thorobred Trail" if x < -310 else "Crosswalk Tunnel" if abs(x - 112) < 15 and abs(y + 87) < 15 else "Campus Trail"
    pins.append({"trail": trail, "xy": [x, y]})
out = ROOT / "web" / "data" / "trail_pins.json"
out.write_text(json.dumps(pins, separators=(",", ":")), encoding="utf-8")
print(len(pins), "pins ->", out, {t: sum(p["trail"] == t for p in pins) for t in {p["trail"] for p in pins}})
