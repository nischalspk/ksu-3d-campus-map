"""Shared helpers: project paths, config loading, area selection."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "ksu.json"
DATA = ROOT / "data"
RAW = DATA / "raw"
LAYERS = DATA / "layers"

AREAS = ("bbox", "test_bbox", "campus_bbox")


def load_config():
    with open(CONFIG, encoding="utf-8") as f:
        return json.load(f)


def get_bbox(cfg, area):
    if area not in AREAS:
        raise SystemExit(f"unknown area {area!r}; choose one of {AREAS}")
    b = cfg[area]
    return b["south"], b["west"], b["north"], b["east"]


def local_crs(cfg):
    """Transverse Mercator centered on the anchor: x east, y north, meters, (0,0) at the anchor.

    Centering on the anchor keeps grid north equal to true north (no UTM convergence),
    so sun azimuths measured from the aerial photo carry straight into Blender.
    """
    from pyproj import CRS
    a = cfg["anchor"]
    return CRS.from_proj4(
        f"+proj=tmerc +lat_0={a['lat']} +lon_0={a['lon']} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
    )


def to_local(cfg):
    """Return a function (lon, lat) -> (x, y) in local meters."""
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", local_crs(cfg), always_xy=True).transform


def local_extent(cfg, area):
    """The box's extent in local meters: (xmin, ymin, xmax, ymax), covering all four corners."""
    s, w, n, e = get_bbox(cfg, area)
    f = to_local(cfg)
    xs, ys = zip(*(f(lon, lat) for lon, lat in ((w, s), (w, n), (e, s), (e, n))))
    return min(xs), min(ys), max(xs), max(ys)


def bbox_tag(area):
    return area.replace("_bbox", "") if area != "bbox" else "full"
