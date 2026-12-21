"""Crop the official-map (map.kysu.edu) first-gallery photos that were captured
as screenshots, and write web/data/photos/*.jpg plus web/data/photos.json
(card name -> file).  Raw screenshots live in data/official/photos_raw/.
Photos belong to Kentucky State University; credit is shown in the info card."""
import json, re, pathlib
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data/official/photos_raw"
OUT = ROOT / "web/data/photos"
OUT.mkdir(parents=True, exist_ok=True)

# crop boxes (left, top, right, bottom) in the raw screenshot; they drop the
# gallery overlay buttons (arrows, 1/N badge, fullscreen) at the edges.
S263 = (62, 0, 408, 205)      # 470x263 captures
W263 = (0, 0, 410, 231)       # same, when no arrows are drawn
S375 = (62, 22, 408, 227)     # 470x375 captures, photo starts y~17
T375 = (62, 48, 408, 253)     # ... two-line title, photo starts y~43
A625 = (62, 305, 408, 510)    # 470x625, one-line title
B625 = (62, 81, 408, 286)     # 470x625, panel expanded
C625 = (62, 108, 408, 313)    # 470x625, two-line title (expanded)
D625 = (62, 304, 408, 509)    # 470x625, two-line title (collapsed)

ITEMS = [
 ("37oqv2","David H. Bradford Hall",S263), ("f9jr7r","Ann Jackson Heartwell Hunter Hall",S263),
 ("n31yg9","Betty A. White Health Center",S263), ("yenskb","Cooperative Extension Building",S263),
 ("xocw6r","George Washington Carver Hall",W263), ("xce5oj","George Washington Carver Hall Annex",W263),
 ("5ldhd9","James Shelton Hathaway Hall",S263), ("daes9x","Paul Garrett Blazer Library",W263),
 ("7a2a31","Julian M. Carroll Academic Services Building (ASB)",T375),
 ("bxdbro","Rufus Ballard Atwood Research Facility",S375), ("woc593","W. Frank Shauntee Hall",S375),
 ("q4e5wi","William Cecilius Bell Gymnasium",S375), ("pjnyax","William H. Exum Center",S375),
 ("1j2hob","Bert Thomas Combs Hall",S375), ("rmbc4d","James L. McCullin Hall",S375),
 ("xo2blq","Kentucky Hall",S375), ("eg5e0n","Mildred Lucille Watkins Chandler Hall",S375),
 ("x7na77","The Halls",S375), ("viqge5","Thorobred Hall",S375),
 ("qyash6","Whitney Moore Young, Jr. Hall",S375), ("z93zfb","Carl McClellan Hill Student Center",S375),
 ("j4d9jk","Edgar Enoch Hume Hall",S375), ("kill3s","Robert H. Jordan Warehouse & Facility Management Building",T375),
 ("xaku91","Alumni Stadium Field House",A625), ("n51h9w","Baseball Field",A625),
 ("kfmqd4","Football Field Complex",A625), ("wa2j9e","Paul W. L. Jones Field House",B625),
 ("xqitmi","State Softball Stadium",A625), ("u9ircg","Campus Entrance",A625),
 ("6uk888","Downtown Annex",B625), ("ny6mgp","Francis Marion Wood Welcome Center and Alumni House",C625),
 ("a791nz","Historic Spring House",B625), ("ugub47","John Henry Jackson Hall",B625),
 ("9tbug1","Mary Smith Clock Tower",B625), ("gja6i2","Rufus Ballard Atwood Outdoor Amphitheater",C625),
 ("wj7mfe","Aquaculture Classroom",A625), ("nljr7o","Aquaculture Pole Barn",A625),
 ("1kj8h1","Aquaculture Production & Technology Lab",D625), ("my2bd7","Fish Hatchery Building",A625),
 ("3m5ts2","High Tunnel Research Complex",A625), ("8fuzxf","Nutrition Labratory",A625),
]

def slug(n): return re.sub(r"[^a-z0-9]+", "-", n.lower()).strip("-")

mapping = {}
for sfx, name, box in ITEMS:
    src = next(RAW.glob(f"*{sfx}.png"))
    im = Image.open(src).convert("RGB").crop(box)
    im = im.resize((im.width * 3 // 2, im.height * 3 // 2), Image.LANCZOS)
    f = f"{slug(name)}.jpg"
    im.save(OUT / f, quality=86, optimize=True)
    mapping[name] = f
(ROOT / "web/data/photos.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8")
print(len(mapping), "photos")
