# Kentucky State University 3D Campus Map

An interactive 3D map of the Kentucky State University campus in Frankfort, Kentucky, that runs in a web
browser. It is built from public map, elevation and aerial data.

> **Unofficial project.** This is not made or endorsed by Kentucky State University. Names, building
> information and descriptions from the [official campus map](https://map.kysu.edu/?id=2152) belong to the university.

**Live demo:** <https://nischalspk.github.io/ksu-3d-campus-map/>  
**Video:** [Watch the 75-second demo](https://nischalspk.github.io/ksu-3d-campus-map/demo.mp4)

![Campus overview with labelled buildings](docs/overview.jpg)

![Close-up of Ann J. Hunter Hall](docs/hunter-hall.jpg)

![A walking route from Hunter Hall to the Alumni Stadium Complex](docs/route.jpg)

## What you can do

- **Fly** over the campus and the surrounding city, or **walk** through it at ground level
- Click a building or landmark to read about it
- **Find a Route:** walking and driving distance and time between two places, with the route drawn on the map
- Switch **basemaps**: 3D campus, flat street maps and aerial imagery
- See the campus boundary, roads, paths, parking lots, athletic fields and trees

## How it was made

| Stage | Tools |
|---|---|
| Get map, building, elevation and aerial data | Python, OpenStreetMap, Overture Maps, USGS 3DEP, KyFromAbove |
| Measure building heights and find trees from lidar | NumPy, SciPy, Shapely |
| Build buildings, roofs, streets and terrain | Python, Blender 5.2 |
| Show it in the browser | JavaScript, [Three.js](https://threejs.org/) |

I built it with [Claude Code](https://claude.com/claude-code), following the Gizmo Labs guide
"Build any city in 3D with Claude Code and Blender".

## My part

It was my first project of this kind. I directed what to build and how it should look and work, compared the
model with the official campus map, and reported what was wrong or missing. For example:

- Asked for the dark pitched roof section on Thorobred Hall to be added
- Spotted a tree standing on the heating plant smokestack and had it removed
- Asked for a less crowded screen, so more of the 3D scene shows
- Asked for a basemap selector and route finding like the ones on the University of Kentucky's interactive map

## Run it on your computer

You need Python 3 and an internet connection (Three.js loads from a CDN).

```
python -m http.server 8080 --directory web
```

Then open <http://localhost:8080>.

## Rebuild the data (optional)

`run.ps1` runs the whole pipeline on Windows. It needs Blender 5.2 and the Python packages `numpy`, `scipy`,
`shapely`, `pyproj`, `pillow`, `matplotlib`, `requests`, `duckdb` and `tifffile`. It downloads several hundred
megabytes of source data. `.\run.ps1 -List` shows the steps.

```
web/        the browser map (this is what gets hosted)
scripts/    data download and processing
config/     area settings and hand-checked building details
```

## Limits

- Building shapes, heights and colours are estimates from public data and aerial photos, not surveys.
- Route times ignore hills, traffic, signals and parking. "Avoid stairs" is not an accessibility check.
- Routes follow OpenStreetMap, so a missing path there is missing here.

## License

The code and files I made are released under the [MIT License](LICENSE). That does not cover the university's names, descriptions and building photos (`web/data/photos/`), or the data and images credited below, which keep their own terms.

## Data credits

- Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL)
- Building footprints: Overture Maps / Microsoft (ODbL)
- Imagery: USDA NAIP 2024; KyFromAbove, Commonwealth of Kentucky
- Elevation and lidar: USGS 3DEP; KyFromAbove
- Sky, leaves and bark: [Poly Haven](https://polyhaven.com/) (CC0)
- Building photos: Kentucky State University, from the [official campus map](https://map.kysu.edu/?id=2152)
