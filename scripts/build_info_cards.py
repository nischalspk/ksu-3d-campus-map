"""Info cards for the browser map, from Kentucky State University's official campus map (map.kysu.edu, id 2152).

Input: data/official/ksu_map_entries.md, the official entries collected by hand through that map's own interface
(it offers no export): "### <id> | <name>" then the entry's text as published there. id "-" = name only.
Categories below are the official map's own lists. Each entry is tied to a place in the 3D map (the 26 named
campus places in web/data/manifest.json): "place" when the entry IS that building, "near" when it has no 3D
building of its own and the nearest place stands in for "fly here" (a stadium field, a walkway). Entries with
neither still appear in search, with a link to the official map.

Output: data/official/info.json  (export_web.py copies it to web/data/info.json)
Run: python build_info_cards.py
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "official" / "ksu_map_entries.md"
OUT = ROOT / "data" / "official" / "info.json"
MANIFEST = ROOT / "web" / "data" / "manifest.json"
OFFICIAL = "https://map.kysu.edu/?id=2152"

CATEGORIES = {
    "Academics": ["Ann Jackson Heartwell Hunter Hall", "Aquaculture Classroom", "Aquaculture Count/Sorting Building",
                  "Aquaculture Pole Barn", "Aquaculture Production & Technology Lab", "Aquaculture Research Facility",
                  "Betty A. White Health Center", "Cooperative Extension Building", "David H. Bradford Hall",
                  "Fish Hatchery Building", "Floating Aquaculture Raceways", "George Washington Carver Hall",
                  "George Washington Carver Hall Annex", "Green House Complex", "High Tunnel Research Complex",
                  "James Shelton Hathaway Hall", "Julian M. Carroll Academic Services Building (ASB)", "Kidding Shed",
                  "Nutrition Labratory", "Paul Garrett Blazer Library", "Rufus Ballard Atwood Research Facility",
                  "W. Frank Shauntee Hall", "William Cecilius Bell Gymnasium", "William H. Exum Center"],
    "Administrative Offices": ["Alumni Stadium Field House", "Carl McClellan Hill Student Center", "Cooperative Extension Building",
                               "Edgar Enoch Hume Hall", "Farm Administrative Offices",
                               "Julian M. Carroll Academic Services Building (ASB)",
                               "Robert H. Jordan Warehouse & Facility Management Building", "W. Frank Shauntee Hall",
                               "William H. Exum Center"],
    "Athletics": ["Alumni Stadium Complex", "Alumni Stadium Field House", "Baseball Field", "Football Field Complex",
                  "Football Practice Fields", "Paul W. L. Jones Field House", "State Softball Stadium", "Tennis Complex",
                  "Track", "W. Frank Shauntee Hall", "William Cecilius Bell Gymnasium", "William H. Exum Center"],
    "Campus Landmarks": ["Alumni Stadium Complex", "Campus Entrance", "Downtown Annex",
                         "Francis Marion Wood Welcome Center and Alumni House", "Henry Ellis Cheaney Brick Plaza",
                         "Historic Spring House", "John Henry Jackson Hall", "LexArts Horse Sculpture",
                         "Mary Evans Sias Pedestrian Walkway", "Mary Smith Clock Tower", "Quattro Cavalli",
                         "Rufus Ballard Atwood Outdoor Amphitheater", "South Campus Entrance", "University Fountain",
                         "Whitney M. Young, Jr. Statue", "Yellow Brick Road"],
    "Agriculture / Land Grant": ["Ann Jackson Heartwell Hunter Hall", "Aquaculture Classroom", "Aquaculture Count/Sorting Building",
                                 "Aquaculture Pole Barn", "Aquaculture Production & Technology Lab",
                                 "Aquaculture Production Lab Water Reservoir", "Aquaculture Research Facility",
                                 "Aquaculture Water Reservoir", "Campus Pumping Station", "Cattle Research Field",
                                 "Center for Sustainability of Farms & Families", "Cooperative Extension Building",
                                 "Entomology Research Plots", "Farm Administrative Offices", "Farm Repair Shop and Barn",
                                 "Fish Hatchery Building", "Floating Aquaculture Raceways", "Goat Barn", "Grain Silo",
                                 "Green House Complex", "Hay Barn", "High Tunnel Research Complex", "Hoop Barn",
                                 "Kidding Shed", "KSU Research Farm", "Maryland Ave. Warehouse Complex",
                                 "MPU Docking Station", "Nutrition Labratory", "Organic Barn", "Organic Shed",
                                 "Paw Paw Research Field", "Paw Paw Research Field Exp.", "Poultry Building",
                                 "Research Equipment Storage", "Rosenwald Center for 4-H Youth Development",
                                 "Rufus Ballard Atwood Research Facility", "Water Runoff Plots", "West Farm"],
    "Construction": ["Chandler Hall Construction Zone"],
    "Greek Monuments": ["Alpha Kappa Alpha Sorority, Inc.", "Alpha Phi Alpha Fraternity, Inc.", "Delta Sigma Theta Sorority, Inc.",
                        "Iota Phi Theta Fraternity, Inc.", "Kappa Alpha Psi Fraternity, Inc.", "Omega Psi Phi Fraternity, Inc.",
                        "Phi Beta Sigma Fraternity, Inc.", "Sigma Gamma Rho Sorority, Inc.", "Zeta Phi Beta Sorority, Inc."],
    "Residential Housing": ["Bert Thomas Combs Hall", "James L. McCullin Hall", "Kentucky Hall",
                            "Mildred Lucille Watkins Chandler Hall", "The Halls", "Thorobred Hall",
                            "Whitney Moore Young, Jr. Hall"],
    "Walking Trails": ["Campus Trail", "Crosswalk Tunnel", "Thorobred Trail"],
}

# official name -> the 3D map's place name (the entry IS that building)
PLACE = {
    "Rufus Ballard Atwood Research Facility": "Rufus Ballard Atwood Research Facility",
    "Ann Jackson Heartwell Hunter Hall": "Ann J. Hunter Hall",
    "John Henry Jackson Hall": "Jackson Hall",
    "Edgar Enoch Hume Hall": "Hume Hall",
    "Carl McClellan Hill Student Center": "Carl M. Hill Student Center/Underwood Cafeteria",
    "Paul Garrett Blazer Library": "Paul G. Blazer Library",
    "Julian M. Carroll Academic Services Building (ASB)": "Julian M. Carroll Academic Services Building",
    "James Shelton Hathaway Hall": "J. S. Hathaway Hall",
    "George Washington Carver Hall": "Carver Hall",
    "William H. Exum Center": "William Exum Center",
    "William Cecilius Bell Gymnasium": "Bell Gym",
    "W. Frank Shauntee Hall": "Shauntee Hall",
    "David H. Bradford Hall": "David H. Bradford Hall",
    "Betty A. White Health Center": "Betty White Health Center",
    "Cooperative Extension Building": "Cooperative Extension Building",
    "Robert H. Jordan Warehouse & Facility Management Building": "R. H. Jordan Maintenance/Warehouse Building",
    "Alumni Stadium Complex": "Alumni Stadium",
    "Bert Thomas Combs Hall": "Bert Combs Hall",
    "James L. McCullin Hall": "James L. McCullin Hall",
    "Kentucky Hall": "Kentucky Hall",
    "Mildred Lucille Watkins Chandler Hall": "M. Chandler Hall",
    "The Halls": "The Halls",
    "Whitney Moore Young, Jr. Hall": "New Whitney Young Hall",
    "Henry Ellis Cheaney Brick Plaza": "Cheaney Plaza",
}
# official name -> nearest 3D place, for things without a building of their own in the 3D map
NEAR = {
    "Mary Smith Clock Tower": "Paul G. Blazer Library",          # "resides in front of Blazer Library"
    "Alumni Stadium Field House": "Alumni Stadium", "Football Field Complex": "Alumni Stadium",
    "Football Practice Fields": "Alumni Stadium", "Baseball Field": "Alumni Stadium", "Tennis Complex": "Alumni Stadium",
    "Track": "Alumni Stadium", "Paul W. L. Jones Field House": "Alumni Stadium",
    "Mary Evans Sias Pedestrian Walkway": "Carl M. Hill Student Center/Underwood Cafeteria",   # Hill Center <-> Hathaway
    "Crosswalk Tunnel": "Carl M. Hill Student Center/Underwood Cafeteria",
    "Rufus Ballard Atwood Outdoor Amphitheater": "Bert Combs Hall",   # "next to McCullin Hall and the Atwood Amphitheater"
    "Chandler Hall Construction Zone": "M. Chandler Hall",
    "Campus Trail": "William Exum Center", "Thorobred Trail": "William Exum Center",   # both start at the Exum Center
}


# official name -> position (local metres) for things that stand on their own: the official map's pins, read
# from its own view (north up, 2.0 m per screen pixel at the zoom it opens a location at; fitted on the Whitney
# Young statue, Jackson Hall and the amphitheater, checked on Quattro Cavalli vs the OSM flagpoles: 2 m apart),
# or OpenStreetMap where it has the thing (statue, amphitheater, Downtown Annex)
POS = {
    "Football Field Complex": (301.0, -822.0),
    "Track": (481.6, -967.8),
    "Tennis Complex": (507.0, -1087.0),
    "Football Practice Fields": (604.5, -1050.6),
    "Aquaculture Research Facility": (45.0, -962.0),
    "Fish Hatchery Building": (102.0, -1030.0),
    "Nutrition Labratory": (166.5, -974.0),
    "Aquaculture Pole Barn": (148.3, -997.0),
    "Aquaculture Classroom": (182.0, -1022.0),
    "Whitney M. Young, Jr. Statue": (-56.1, -25.6),            # OSM tourism=artwork
    "Rufus Ballard Atwood Outdoor Amphitheater": (-6.3, 271.0),  # OSM amenity=theatre
    "Kentucky State University Downtown Annex": None,
    "Downtown Annex": (-1973.9, -397.9),                        # OSM building
    "George Washington Carver Hall Annex": (-11.1, 181.9),       # the middle of the annex, from the aerial photo
    "Quattro Cavalli": (-226.1, -173.6),
    "Mary Smith Clock Tower": (-50.1, 196.4),
    "Yellow Brick Road": (-16.1, 146.4),
    "Red Barn": (332.0, 173.5), "Motor Pool": (339.5, 84.0),
    "Francis Marion Wood Welcome Center and Alumni House": (246.8, 109.3),  # the middle of the house
    "University Fountain": (69.9, 66.4),
    "Mary Evans Sias Pedestrian Walkway": (129.9, -80.8),       # the middle of the span over East Main Street
    "Crosswalk Tunnel": (117.5, -89.8),                         # under East Main Street, ramp south / stair north
    "LexArts Horse Sculpture": (215.9, -141.6),
    "Campus Entrance": (-287.9, -210.8),
    "Thorobred Hall": (256.0, -126.0),
    "Historic Spring House": (502.6, -495.6),
    "South Campus Entrance": (-28.2, -1037.9),
    # labels of the official map's "Building Labels" layer, placed on the buildings they name
    "High Tunnel Research Complex": (393.0, -283.0),
    "Paul W. L. Jones Field House": (120.5, -325.0),
    "Aquaculture Production & Technology Lab": (191.0, -693.0),
    "Alumni Stadium Field House": (385.0, -931.0),
    "Baseball Field": (259.0, -995.0),
}
# label heights above the roofs (local metres), where 4 m over the ground is not enough
LABEL_Z = {"Fish Hatchery Building": -16.0, "Nutrition Labratory": -12.0,
           "Aquaculture Pole Barn": -12.0, "Aquaculture Classroom": -11.5, "High Tunnel Research Complex": -21.0, "Paul W. L. Jones Field House": -20.0,
           "Aquaculture Production & Technology Lab": -15.0, "Alumni Stadium Field House": -10.0,
           "Historic Spring House": -25.0
}
POS.pop("Kentucky State University Downtown Annex")
# the nine Greek markers stand together (their pins overlap even zoomed in); a small ring around the cluster
GREEK_CENTER, GREEK_R = (35.9, 58.4), 7.0


def parse():
    text = SRC.read_text(encoding="utf-8")
    out, cur = [], None
    for line in text.splitlines():
        m = re.match(r"^### (\S+) \| (.+)$", line)
        if m:
            cur = {"id": None if m[1] == "-" else int(m[1]), "name": m[2].strip(), "lines": []}
            out.append(cur)
        elif line.startswith("#"):
            cur = None
        elif cur is not None:
            cur["lines"].append(line)
    for e in out:
        body = "\n".join(e.pop("lines")).strip()
        if body.startswith("(same text as"):
            ref = re.search(r"(\d{6,})", body)
            body = next(x["body"] for x in out if x["id"] == int(ref[1])) if ref else ""
        e["body"] = body
    return out


def main():
    entries = parse()
    places = {p["name"]: p["id"] for p in json.loads(MANIFEST.read_text(encoding="utf-8"))["places"]}
    names = {e["name"] for e in entries}
    for cat, members in CATEGORIES.items():
        missing = [n for n in members if n not in names]
        assert not missing, f"{cat}: not collected: {missing}"
    for table in (PLACE, NEAR):
        for official, place in table.items():
            assert official in names, f"unknown official name {official}"
            assert place in places, f"unknown 3D place {place}"
    for n in POS:
        assert n in names, f"unknown official name {n}"
    greek = sorted(CATEGORIES["Greek Monuments"])
    pos = dict(POS)
    for i, n in enumerate(greek):
        a = 2 * math.pi * i / len(greek)
        pos[n] = (GREEK_CENTER[0] + GREEK_R * math.cos(a), GREEK_CENTER[1] + GREEK_R * math.sin(a))
    cards = []
    for e in entries:
        paras = [p.strip() for p in re.split(r"\n\s*\n", e["body"]) if p.strip()]
        p = pos.get(e["name"])
        cards.append({
            "name": e["name"],
            "cats": [c for c, members in CATEGORIES.items() if e["name"] in members],
            "text": paras,
            "place": places.get(PLACE.get(e["name"])),
            # a position of its own beats "near": fly to the thing itself
            "near": None if p else places.get(NEAR.get(e["name"])),
            "pos": [round(p[0], 1), round(p[1], 1)] if p else None,
            "url": f"{OFFICIAL}#!m/{e['id']}" if e["id"] else f"{OFFICIAL}#!s/{e['name']}",
        })
        if e["name"] in LABEL_Z:
            cards[-1]["z"] = LABEL_Z[e["name"]]
        if e["name"] == "Campus Entrance":
            cards[-1]["z"] = -4.2                # above the gate's arch
        if e["name"] == "Whitney M. Young, Jr. Statue":
            cards[-1]["z"] = 0.0                 # above the figure
        if e["name"] == "Rufus Ballard Atwood Outdoor Amphitheater":
            cards[-1]["z"] = 2.0                 # above the colonnade
        if e["name"] == "George Washington Carver Hall Annex":
            cards[-1]["z"] = 6.0                 # above its roof
        if e["name"] == "Francis Marion Wood Welcome Center and Alumni House":
            cards[-1]["z"] = 9.0                 # above the ridge
        if e["name"] == "Mary Evans Sias Pedestrian Walkway":
            cards[-1]["z"] = 0.6                 # its tag stands over the arch and its sign, not on the road below
    # two places the official map labels without a description of their own
    for name, cat, xy, z, text in (
            ("Campus Police Station", "Administrative Offices", (-291.0, -72.0), 2.0,
             "Shown on the official KSU campus map at the north end of the William H. Exum Center."),
            ("Entrance Gate", "Campus Landmarks", (-240.8, -119.9), -7.0,
             "The entrance booth on University Drive, shown as Entrance Gate on the official KSU campus map."),
            ("Gas Pump Station", "Campus Landmarks", (-154.2, 23.8), None,
             "The fuel pumps in the maintenance yard beside the Cooperative Extension Building."),
            ("Hillcrest (President's House)", "Campus Landmarks", (531.0, -566.0), -9.0,
             "The Kentucky State University President's House."),
            ("Stable Club Complex", "Athletics", (372.0, -837.0), -11.5,
             "Shown on the official KSU campus map beside the Alumni Stadium football field.")):
        cards.append({"name": name, "cats": [cat], "text": [text], "place": None, "near": None,
                      "pos": list(xy), "url": f"{OFFICIAL}"})
        if z is not None:
            cards[-1]["z"] = z
    cards.append({"name": "James A. Jordan Utility Building", "cats": ["Administrative Offices"],
                  "text": ["Shown on the official KSU campus map north of the Robert H. Jordan Warehouse."],
                  "place": places.get("James A. Jordan Utility Building"), "near": None, "pos": None, "url": f"{OFFICIAL}"})
    cards.sort(key=lambda c: c["name"].lower())
    out = {"source": "Kentucky State University official campus map, map.kysu.edu (collected 2026-12-12)",
           "categories": list(CATEGORIES), "cards": cards}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    on3d = sum(1 for c in cards if c["place"]); near = sum(1 for c in cards if c["near"])
    own = sum(1 for c in cards if c["pos"] and not c["place"])
    print(f"{len(cards)} cards ({sum(1 for c in cards if c['text'])} with text): {on3d} on a 3D building, "
          f"{own} with a marker of their own, {near} near a building, "
          f"{len(cards) - on3d - own - near} search-only -> {OUT}")
    unused = sorted(set(places) - set(PLACE.values()) - set(NEAR.values()))
    print("3D places with no official entry:", unused)


if __name__ == "__main__":
    main()
