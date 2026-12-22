# KSU 3D Campus Map — project notes

Following the Gizmo Labs guide "Build any city in 3D with Claude Code and Blender"
(https://gizmo-labs.com/guides/claude-code-blender-city/), with Kentucky State University
(Frankfort, KY) in place of Rome. These notes let a new session pick up where the last stopped.

## Rules carried over from the guide
- Blender runs headless: `blender --background --python-exit-code 1 --python <script> -- <args>`.
- One script per stage; each reads files and writes files; any stage can re-run alone; downloads are cached.
- One config file per place: `config/ksu.json` (anchor, box, cameras). Meters from the anchor, Z up.
- Check work automatically: a 2D check map before Blender, low-res test renders from the same named cameras,
  geometry tests (roofs closed and facing up, no trees on water, no gray missing tiles).
- Start with the small `test_bbox`, one stage at a time, one fixed camera, then grow to `bbox`.

## The ten stages, adapted to KSU
| # | Stage | Rome (guide) | KSU (this project) |
|---|-------|--------------|--------------------|
| 1 | Place | Colosseum anchor, 13 km box | Campus centroid anchor, ~4.7 x 4 km box incl. river + Capitol |
| 2 | Map data | Geofabrik extract + osmium | Box is small, so the Overpass API is fine (no osmium needed) |
| 3 | Elevation | SRTM 30 m via OpenTopoData, filtered to bare earth | SRTM works; better: Kentucky's statewide lidar DEM (KyFromAbove / USGS 3DEP), already bare earth — to verify |
| 4 | Buildings | height tag → levels → local estimate | Same rules; tune defaults for a campus (dorms, halls, low-rise) |
| 5 | Check map | matplotlib plot by height | Same |
| 6 | Detail where camera goes | 1.5 km inner zone | 900 m inner zone (whole campus) |
| 7 | Blender scene | headless build to .blend | Same |
| 8 | Satellite drape | Esri imagery (teaching only, not licensed for sale) | Prefer KyFromAbove orthoimagery (public) — to verify |
| 9 | Roofs + landmarks | pitched roofs, stone monuments | Pitched roofs; landmarks like Hill Hall / Jackson Hall get their own rules |
| 10 | Light, sky, renders | sun matched to photo shadows, Poly Haven sky, Cycles 4K | Same |

## Environment (checked 2026-12-10)
- Blender 5.2 at `C:\Program Files\Blender Foundation\Blender 5.2\blender.exe` (not on PATH; bundles Python 3.13)
- System Python 3.15.1; no geo packages installed yet (shapely, pyproj, numpy, matplotlib, requests needed)
- No `make` or `osmium`; a Python `run.py` task runner will stand in for the Makefile

- Python packages installed with `pip install --user`: requests, numpy, shapely 2.2, pyproj 3.8, matplotlib

## How to run (from `scripts/`)
```
python fetch_osm.py --area bbox       # Stage 2a: Overpass download, cached in data/raw/osm_full.json (--force to refresh)
python split_layers.py --area bbox    # Stage 2b: GeoJSON layers in data/layers/full/
```
```
python fetch_dem.py --area bbox --cell 2   # Stage 3: USGS 3DEP bare-earth grid -> data/dem/dem_full.npy + .json
python check_dem.py --area bbox            # Stage 3 check: tests + data/preview/dem_full.png
```
```
python fetch_overture.py --area bbox       # Stage 2c: Microsoft/Overture footprints missing from OSM (run before stage 4)
python process_buildings.py --area bbox    # Stage 4: heights + ground for every building; all layers -> data/processed/full/ (local meters)
```
Hand-set heights live in `config/campus_heights.json` (KSU buildings + Capitol, Old Capitol, Courthouse).
They are FIRST GUESSES (`checked: false`); correct floors there and re-run stage 4.

Local frame: transverse Mercator centered on the anchor (`common.local_crs`), so grid north = true north.
DEM rows run north to south; `dem_*.json` holds x_min / y_max / cell for converting between meters and rows/cols.

```
python paint_ground.py --area bbox         # Stage 7 prep: flat-color ground texture
python place_props.py --area bbox          # Stage 7 prep: trees + lamps (data/props/full)
# from the project root; Blender is not on PATH:
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --background --factory-startup --python-exit-code 1 --python scripts/blender/build_scene.py -- --area full
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --background data/blend/ksu_full.blend --python-exit-code 1 --python scripts/blender/render_test.py -- --cams hero campus topdown --res 960 --samples 24 --tag stage7
```
Blender scripts use `--area full` (the folder tag); system-Python scripts use `--area bbox` (the config key).

`--area` is one of `bbox` (full), `test_bbox`, `campus_bbox`, all read from `config/ksu.json`.
overpass-api.de is often busy (HTTP 502); the fetch script retries with backoff and a second mirror.

## Status
- [x] Stage 1: `config/ksu.json` written
- [x] Stage 2 (2026-12-10): 3,502 OSM elements -> 983 buildings, 1,374 road and 860 path segments, 13 water areas
      (Kentucky River included, ~56 ha), 86 green areas, 106 parking lots, 16 trees, KSU boundary.
- [x] Stage 3 (2026-12-10): USGS 3DEP (KyFromAbove lidar) bare earth, resampled to a 2 m local grid,
      2367 x 2000 cells. Ground 142-250 m (river ~144 m, KSU buildings 205-238 m, anchor 198 m).
      Checks pass: no holes, river in the lowest 15%. SRTM and its rooftop filtering were not needed.
- [x] Stage 4 (2026-12-10): 982 buildings. Heights: 84% type/size estimates, 11% small (<70 m2, 3.5 m),
      3% hand guesses, 2% OSM. Median 6.6 m, max 25.5 m. 74 in the 900 m inner zone, 908 outer.
      Walls start 0.3 m below the lowest ground under each footprint; roof = mean ground + height
      (uphill wall kept >= 60% of height). All z values are meters above sea level (anchor ground 235.26 m).
      Other layers projected to local meters; Blender reads only data/processed/.
- [x] Stage 5 (2026-12-10): `python check_map.py --area bbox` -> data/preview/check_full.png. Tests pass
      (layers present, heights spread, nothing outside the box, anchor on campus, no buildings in water).
      Box, river, roads, campus and inner zone all look right.
      FOUND: most residential neighborhoods are missing from OSM. The street grid is there but houses are not;
      8 tiles of 500 m have 3-4 km of residential street and 0-18 buildings (worst: just N and SW of campus,
      and the hills E and S).
- [x] Gap fill (2026-12-10): `python fetch_overture.py --area bbox` (Overture 2026-11-18.0 via duckdb, cached in
      data/raw/overture_buildings_full.geojson). Added 5,274 Microsoft ML footprints that OSM lacks (Overture
      already removes ones overlapping OSM; the script re-checks). OSM buildings are never replaced.
      Now 6,256 buildings (924 in the inner zone). 4,877 carry Microsoft's ML-estimated heights
      (median 4.4 m, p95 6.6 m, labeled `ml_height`, floor 3 m). The check map shows no empty neighborhoods.
      Height rule changed: a known building type now beats the neighbor median (neighbors are mostly houses),
      and untyped buildings never go below their footprint-size height, so downtown blocks keep their size.
- [x] Stage 6 (2026-12-10): `python build_meshes.py --area bbox` -> data/mesh/full/*.npz + manifest.json +
      buildings_table.json (8 s). Inner zone: 924 buildings, 17,380 window panes, streets draped on the lidar
      (23 ha asphalt, 8.3 ha sidewalk, paths, dashed center lines). Outer: 5,332 plain blocks in 80 tiles of
      500 m. 9 bridge decks everywhere. 192k triangles in all (Rome inner zone alone was 9.7M).
      Tests pass: valid indices, every roof closes (area = footprint), no roof/ground triangle faces down.
      Mesh z is relative to z0 = 235.0 m (manifest). Materials: wall roof glass asphalt sidewalk marking path bridge.
      Preview: `python preview_meshes.py` -> data/preview/mesh_full.png (matplotlib, core of campus only).
      Outer roads are not geometry: stage 7 must paint them into the ground texture.
- [x] Stage 7 (2026-12-10): headless Blender scene, data/blend/ksu_full.blend (49 MB, built in ~2 s).
      Terrain 1184x1000 at 4 m with the flat-color ground texture (1 m/px, outer roads painted in).
      83 mesh objects (inner buildings, inner streets, bridges, 80 outer tiles) in collections; materials vary
      per building by a face attribute (`rand`), KSU buildings in brick tones (`campus`).
      6,878 rule-based trees + 786 street lamps as Geometry Nodes instances. Cameras hero / campus / topdown
      from config. Placeholder sun (38 deg, az 165) + plain blue world until stage 9.
      Test renders (Cycles, OptiX on the RTX 500 Ada laptop GPU, 960 px, 24 samples): 2-4 s per frame, no
      clipped or crushed pixels -> data/renders/stage7_*.png. The stage 6 "spiky road" worry did not show up.
- [x] Poly Haven leaves + cloudy sky (2026-12-10), as in the guide. Downloaded (27.7 MB, CC0) to data/assets/polyhaven:
      kloofendal_48d_partly_cloudy_puresky_4k.hdr (19.7 MB); jacaranda_tree leaves diff 2k jpg, leaves alpha 2k png,
      leaves nor_gl 2k jpg, trunk diff 2k jpg. Re-download: https://dl.polyhaven.org/file/ph-assets/... (see run.ps1 step "assets").
      Trees: round/oval crowns are a shaded core (80% size) + 64/52 leaf cards with the sprig texture (cutout,
      normal map, 20% translucency, per-tree green variation); conifers stay solid. Bark uses the trunk texture.
      Sky: HDRI shown to the camera only (Light Path > Is Camera Ray), strength 2.2; the physical sky still lights
      the scene. Rotated so its sun (compass 124.2 at zero rotation) lands on the photo sun (109): turn 344.8 deg.
      The first estimate from the brightest pixel was mirrored (304.2); confirmed by rendering small frames toward
      four azimuths (brightest at 109 now).
- [x] KSU building detail (2026-12-10): scripts/lidar_roofs.py, used by build_meshes.py for on_campus buildings
      in the inner zone (45 buildings). Roof = KyFromAbove first-return DSM (1 m) over the footprint:
      lidar window slid +-2 px to best fit the outline (Atwood and Hunter were both 1 m off), pixels < 1.5 m above
      ground dropped, 3x3 median, overhanging green trees removed, outer 1.3 m ring refilled from inside (no
      sagging eaves), flat areas grown into levels and snapped to their median (terrace()). Walls rise to the
      roof edge height measured every metre; windows stop below the local wall top. KY lidar vs 3DEP offset 0.00 m.
      Why: stage 9's percentile rule made Hunter Hall (flat + lower annex) a hip roof, and gave Atwood
      (flat membrane wing + shingled roof with dormers) one hip roof.
      Roof colors: every roof now samples the photos straight down (material "roof" = medium > sharp NAIP >
      campus3in). campus3in = KyFromAbove Phase 3 3-inch over a 1.4 km square around campus at 0.2 m
      (fetch_imagery.py --only campus3in); leaf-off, so used for roofs only.
      Roof lean fix (2026-12-10): the 3-inch photo is not a true ortho, so tall roofs sit metres off their
      footprints (Exum Center: 3.0 m W, 1.8 m S) and the straight-down projection painted wall/parking on
      roof edges. `fix_roof_lean.py` (run.ps1 step roofphoto) cross-correlates lidar height edges with photo
      edges per building (lean varies across the mosaic, so no single model), borrows neighbours' lean per
      metre for weak matches (140 of 438 clear), and writes data/imagery/campus3in_roofs.jpg with each roof
      moved back over its footprint; the roof material uses it. Also: steep roof faces (steps between lidar
      roof levels) get a plain facade color instead of stretched photo streaks; on campus roofs anything
      steeper than ~35-45 deg counts as a step, elsewhere only near-vertical faces (keeps pitched houses).
- [x] Realistic look (2026-12-10), after the guide's satellite-map frame:
      * NAIP was hazy and blue (dark pixels ~0.34 blue, blue the brightest channel on average), so the
        drape rendered teal and flat. `grade_imagery.py` (run.ps1 step grade) sets per-channel black/white
        points (0.3/99.7 percentiles), gamma 0.92 and a warm balance -> data/imagery/<layer>_graded.jpg;
        photo_material uses those when present (and skips its own warm tint then).
      * Streets, sidewalks, paths and markings show the aerial photo (real asphalt, lane lines, cars)
        instead of flat CG colors (PHOTO_STREETS in build_scene.py); curb faces get plain concrete, and
        the street sheets (floating 0.3-0.45 m over the terrain) cast no shadows, which had drawn black
        outlines along every path.
      * Light: sun 5.0 and warmer (1.0, 0.94, 0.84), sky fill 0.2, AgX High Contrast, exposure -0.7.
      * Still soft up close: NAIP is 0.6 m; the 3-inch photo is winter (leaf-off), so roofs only.
- [x] Browser map (2026-12-10), the video's last step (youtube.com/watch?v=ErXOEkNMImU, "In the browser"):
      fly over or walk through the campus in a web page (Three.js r187, vendored in web/node_modules).
      `.\run.ps1 web` exports, `.\run.ps1 serve` opens http://localhost:8080 (a local server is needed;
      opening index.html as a file won't load the data).
      * `scripts/blender/export_sky.py`: the Poly Haven HDRI tone-mapped to sky.jpg + the sun's column.
      * `scripts/export_web.py` -> web/data (74 MB): buildings/streets as flat-shaded triangle lists with
        per-vertex colors, sorted into flat / roof-photo / ground-photo groups (same color rules, steep-roof
        and curb cut-offs as Blender); 4 m terrain heights; horizon rings; trees per 500 m tile and kind;
        textures at <= 4096 px; a 1 m building-footprint bitmask (3 km square) for walking.
      * Viewer (web/main.js): one root group turns Z-up into Y-up; photo materials sample the aerial
        layers by local x/y (no UVs), finest layer on top, as in Blender. Sun from config/sun.json with a
        shadow box that follows the view; the cloudy sky turned onto the sun; AgX; distance haze (fog).
      * LOD: terrain tiles 4 m near (< 1.1 km), 16 m far, with skirts against cracks; trees with leaf cards
        < 200 m, solid crowns < 700 m, 20-triangle crowns beyond. Resolution drops when fps < 32 and
        comes back above 55 (`?fixedres=1` turns that off). `?view=atwood` etc. picks the start view.
      * Walk mode: pointer lock, WASD, Shift to run, Space to rise; eye 1.7 m over the lidar ground;
        starts on open ground near what you were looking at; slides along walls (footprint mask).
      * Tested in the Claude browser pane (Intel Arc iGPU, frames throttled there, so its fps means
        nothing): loads in ~5.5 s, ~3.3-3.9 M triangles drawn from the campus views.
      * Online (2026-12-10): published as a Claude artifact, https://claude.ai/artifact/VjTLStoVaRMM2wo92NHaH3
        (slug e8ad59bb-54c3-4028-8127-0c87836314b6), private until shared from its Share menu. For
        hosting: Three.js 0.187.0 from cdn.jsdelivr.net (allowed by the page's security policy), binary
        arrays as base64 .b64.txt (the host serves no .bin), images fetched into blob: URLs, start views
        from the link's #hash (#atwood, #hero-south...), drag-to-look when pointer lock is refused.
        Upload in batches of <= 40 MB (99 files, 83 MB); republish with base_version = the live version.
        Campus buildings picker: export_places() in export_web.py makes a view for each named KSU
        building (24; the Guard Shack is skipped) plus Alumni Stadium: camera to the south-east (sun side),
        1.5x the footprint span + 2.5x the height + 30 m back (70-320 m), ~30 deg down; link #<name-slug>.
        Name tags: HTML over the canvas (always readable), anchored on each roof (places[].anchor), KSU
        green/gold pill + icon picked from the name (library, sports, student center, health, maintenance,
        agriculture, else a building), stem + pulsing marker; fade past 3.2 km (0.9 km walking), shrink
        with distance, nearer tag wins an overlap, click = go there. "Labels" toggles them (remembered in
        localStorage); the menu folds to its title, folded from the start under 760 px wide.
        Realistic buildings, step 1 (2026-12-10): no new data, better generic detail.
          * build_meshes.add_windows is now a facade builder: a window style per building fixed by its id
            (punched, paired or continuous bands; small panes on houses), rows on every 3.8 m floor that
            fits, stone sills, glass double doors + canopy on the wall facing the nearest path or street,
            stone coping in 3 m pieces along flat roof edges (follows lidar roofs). 12,347 windows,
            +32k stone triangles.
          * Walls: Poly Haven brick_wall_09 (2.01 m tile) on red-brown walls (red/blue > ~1.4), beige_wall_001
            (3 m) elsewhere, times each building's own color with the texture's mean divided out.
            Browser: kinds 3 glass (reflects the sky), 4 brick, 5 plaster; walls get uv (along-wall, up)
            and a height-above-base byte for darkening the foot of the wall (wall run only, 95 MB total).
            Blender: box-projected textures + mortar bump (bevel feeds the bump).
          * Next options: a per-building spec from photos (materials, window type, columns) for the
            signature buildings, or phone-photo scans of a few.
        Realistic buildings, step 2 (2026-12-10): reference footage in reference/ (drone 83 s 720p,
          DJI Phantom 3, spring; ground drive 10.4 min 1080p). No GPS/SRT, compressed: good for looks,
          not for scans. reference/_which_building.jpg = 12 numbered frames, named by the user.
          * config/building_specs.json: per-building wall material (brick/plaster/stone/glass), color,
            window style (punched/paired/tall/band/none), floor bands; each entry notes the frames it came
            from. 10 described: Carroll (white concrete, bands), Hathaway (dark brown-grey concrete,
            bands), its glass stair tower (w1330053742), Cooperative Extension, Atwood, Carl M. Hill
            (brick + cream floor bands), Hume Hall (grey stone, Poly Haven stone_brick_wall_001, 2.5 m),
            New Whitney Young, The Halls, Exum (light grey panels, no windows).
          * Extras: heating-plant smokestack at (-108.5, 30.5), 39.5 m (lidar spike, drone 0:04);
            enclosed footbridges along OSM footway bridge=yes (Hathaway - Carl M. Hill over East Main
            Street), no longer draped on the road.
          * Flow: build_meshes reads the specs into buildings_table.json (wall_mat, wall_rgb); export_web
            and build_scene (face attributes spec_mat, spec_r/g/b) take color and material from there.
          * Cheaney Plaza (not in OSM): the user placed it between Hume Hall and the Student Center; the
            round hedged plaza in the 3-inch photo is at (46, 88). It's in _extras.places of
            building_specs.json, so export_places gives it a view, a link (#cheaney-plaza) and a flag tag.
        Sharp summer ground (2026-12-10): `pansharpen_ground.py` (run.ps1 step summer) ->
          data/imagery/campus_summer.jpg, 0.2 m over the campus3in square (1.4 km). Per channel, NAIP over
          the 3-inch photo at NAIP's 0.6 m pixels (linear light, lightly smoothed) is a seasonal color map;
          the full-res 3-inch photo times that map keeps its edges and paver/paint detail in summer colors.
          Where the map would brighten > ~2x (deep winter shadow) or darken < ~0.5x (summer tree crown) it
          fades to plain NAIP (~26% of the square). Alignment by phase correlation: 0.6 m N.
          Tried first and dropped: ratio pan-sharpening (too little gain) and a guided filter (blurred:
          it can only pass on structure both photos share).
          Blender: top ground/street layer. Browser: 4 tiles of 3500 px (tex_cs_*), full 0.2 m.
          Browser close range: grass_ground / asphalt_01 (Poly Haven) brightness patterns fade in within
          18-70 m of the camera (grass where the photo is green), colors stay the photo's.
          Updates: index.html loads main.js?v=<export time> and every data request carries that stamp,
          so browsers never mix a new page with cached old code (this bit the local test once).
          Known: summer tree shadows are baked into NAIP (dark blue patches under the 3D trees' own
          shadows); thin winter branch shadows show as faint streaks on lawns.
        Clean roofs (2026-12-10), lidar_roofs.py, all 45 KSU lidar roofs:
          * planarize(): region growing on the 1 m roof grid (seeds = most planar 3x3 windows, join within
            0.30 m of the region's plane, refit as it grows); < 8 m2 regions go to the best-fitting
            neighbour; planes flatter than ~4 deg are made exactly level; planes carried past the measured
            roof so eaves keep their slope. Replaces terrace() (kept only for comparisons).
          * add_planar_building(): one polygon per plane (pixel regions traced, shared edges straightened
            together with shapely.coverage_simplify 1.2 m, clipped to the footprint), triangulated at the
            plane's heights. Where planes meet within 0.6 m they share the highest height (seamless ridges,
            hips); bigger differences get a vertical step face (wall material). Walls are cut wherever a
            plane edge meets the outline and topped by the plane above. Falls back to the height field if
            the polygons don't cover the footprint (0 of 45 so far).
          * Building triangles 297k -> 198k. Lost: small rooftop units (HVAC boxes) are flattened into the
            roof plane. A few real >0.6 m steps along hips still show as short brick slivers.
        Link-preview picture: web/thumb.jpg (1200x630 crop of final_4k_campus.png), named in index.html
        by <link rel="artifact-thumbnail">.
      Cameras added: atwood, hunter. Renders: data/renders/ksu_detail3_*.png, final_4k_{atwood,hunter,campus}.png.
      Limits: walls are still generic brick with a regular window grid; facades (entrances, real window
      layout, materials) are not in aerial data and need photos or a per-building spec.
- [x] Stage 10 (2026-12-10): `measure_sun.py` fits the sun to the photo's shadows (each building's roof outline
      moved h/tan(el) away from the sun; darkest fit wins; 1,366 buildings): azimuth 109, elevation 64
      (summer late morning) -> config/sun.json, plot data/preview/sun_fit.png. Blender: Sun lamp at that angle +
      multiple-scattering Sky Texture turned to it (sky sun_rotation = compass azimuth, probed), sun disc off,
      sky strength 0.25. Distance haze on the ground (emission mix, 1 - exp(-d/45 km)), photo grade
      (sat 1.18, warm multiply), shader bevels (wall/roof/stone/bridge), 3 tree kinds (round/oval/conifer,
      ~12% conifer) with per-instance leaf greens, depth of field focused on each camera's target,
      AgX Medium High Contrast, exposure -0.7, 128 samples default. New camera hero_south (sun from the side;
      the original hero looks down-sun and reads flat). Test frames ~25-30 s at 960 px / 32 spp.
      Final: 4K, 64 spp -> data/renders/final_4k_*.png (hero_south, campus, capitol, hero; 1-2 min each).
      Fixed after the first 4K pass: brown facets on tree crowns. bmesh face order is not creation order, so
      bark is now assigned by shape (faces hugging the trunk axis); leaf subsurface removed.
      Possible next steps: detailed Capitol model (guide's model-from-image method), real leaf/bark textures
      and a cloudy HDRI sky from Poly Haven (CC0; needs downloads), KSU landmark details (Hathaway, Jackson),
      leaf-off winter version from the 3-inch KyFromAbove imagery.
      Whole pipeline: `.\run.ps1` (or `.\run.ps1 -List`, `.\run.ps1 scene render`, `.\run.ps1 final`).
- [x] Stage 9 (2026-12-10): scripts/roofs.py, used by build_meshes.py. Inner-zone roofs from the lidar profile:
      rise = (p90 - p50) / 0.4; rise >= 1.2 m -> hip roof (height grows with distance from the outline, capped
      at ~42 deg; works for any outline), else flat. Result: 686 hip, 238 flat, 0 fallbacks; every roof closes.
      Walls stop at the eave, windows stop below it. Landmarks (Capitol, Old Capitol, Courthouse) are built
      in their own mesh/collection wherever they are: stone body, no windows, drum + dome + lantern placed at
      the lidar peak, radius from the high blob, top = lidar max (Capitol r 10.4 m, top 65.2 m).
      Materials added: stone, dome. New camera `capitol`. 336k triangles; renders -> data/renders/stage9_*.png.
- [ ] Stage 8 (in progress 2026-12-10). Sources chosen (all public, from kyraster.ky.gov):
      * Imagery: NAIP 2024 (summer, leaf-on, 0.6 m) for all three layers: sharp 3.4 km @ 0.6 m,
        medium 13 km @ 2 m, coarse 120 km @ 15 m. Requested in the local frame (WKT), so UVs are linear.
        KyFromAbove Phase 3 is 3-inch and much sharper, but flown leaf-off (bare brown trees); kept as an
        option (Ky_KYAPED_Phase3_3IN) if a winter look or more detail is wanted. Franklin 2019 6-inch also leaf-off.
        Unlike the guide's Esri imagery, NAIP is public domain, so renders can be used freely.
      * Trees: KyFromAbove Phase 2 first-return DSM minus Phase 2 DEM (both 2 ft, US survey feet) -> nDSM,
        plus NAIP greenness; treetops = local maxima, scaled by measured height.
      * Horizon: 3DEP terrain rings, mid 13 km @ 10 m, far 120 km @ 150 m, with earth-curvature drop beyond 3 km.
- [x] Stage 8 (2026-12-10): `fetch_imagery.py` (sharp 5667 px, medium 6500 px, coarse 8000 px JPG + 1 m lidar
      DSM/DTM over the box), `fetch_dem_rings.py`, `find_trees.py`, then build_scene.py (default --ground photo).
      Trees: canopy 18% of the box (345 ha), 75,035 treetops, median 14.7 m, p90 22.7 m (replaces stage 7's
      6,878 rule-based trees; place_props.py would overwrite them, so run find_trees.py after it).
      Ground shader maps world position to each layer (CLIP alpha cascades sharp > medium > coarse), no UVs.
      .blend 116 MB, built in 7 s; test renders 7-8 s each -> data/renders/stage8_*.png. Ground reaches the
      horizon with the curvature drop (255 m at 60 km). `--ground flat` still builds the stage 7 look.
- [x] Browser lighting (2026-12-11, web/main.js only, no re-export needed):
      * Ambient occlusion: three's GTAOPass, read from the frame's own depth (scene drawn once), AO at half
        size, radius = 4% of the camera's distance to its target (2.5-14 m), thickness = 1.6 x radius (the
        shader drops occluders deeper than `thickness` along the view; at 1-4 m aerial views got no AO at all).
        Frame goes scene -> HalfFloat MSAA target -> GTAO blend -> OutputPass (AgX + sRGB) -> screen.
        Auto-off after 2 slow seconds at the lowest resolution; ?ao=0 off, ?ao=1 always on.
      * Depth: reversedDepthBuffer (float) replaces the logarithmic buffer, because GTAO can't read log depth.
        Browsers without EXT_clip_control fall back to the log buffer with AO off. No road/ground flicker seen
        at the capitol view.
      * Balance: sun 3.2 -> 3.7 (0xffeccc), hemisphere 0.55 -> 0.32, sky env 0.35 -> 0.28, shadow radius 2.
        Flat ground gets about the same total (sun at 64 deg), shaded walls are clearly darker than lit ones.
- [x] Close-up trees (2026-12-11, web/main.js only): the near level (tiles within ~550 m) is rebuilt.
      * Broadleaf: trunk up into the crown plus 5 limbs; 140/115 smaller sprig cards spread through the crown
        depth (most near the surface), vertex-shaded darker inside and lower; a smaller dark core (0.55 x,
        lifted 0.3 m) so the sky doesn't show through. At 0.68 x the core poked out under the leaves.
      * Evergreen: trunk to the tip, drooping sprig whorls every ~0.3 m (11 per whorl at the bottom, 5 at
        the top), dark at the trunk and light at the tips, around a thin dark cone; mid/far cones now a darker
        evergreen green instead of the broadleaf green.
      * Cards keep their outward normal on both faces (no dark back sides), alpha-to-coverage edges, and
        everything sways in a light breeze (vertex shader, phase per tree; leaf cards also flutter).
      * Cost: ~4.2M triangles drawn at the Hume Hall view (was ~3.1M).
- [x] Bark, oak and maple (2026-12-11): `scripts/make_tree_textures.py` draws them (no download, no license):
      * bark_oak_diff/nor_gl.jpg: seamless 1024 px tile (~0.9 m), ridged vertical plates with V furrows,
        faint cross-cracks, a little lichen; normal map OpenGL-style. The Poly Haven jacaranda trunk image
        is an unwrapped atlas and can't tile. Bark UVs scaled per cylinder (whole repeats around).
      * {oak,maple}_leaves_diff.jpg + _alpha.png: 2 branchlets per image (cards pick a half), ~30 leaves
        each, ~29% cover; lobed oak leaves, dark green; five-lobed maple, lighter. Color spread under
        the transparent parts to avoid dark mipmap fringes.
      * Round crowns (kind 0) are oaks, the taller ones (kind 1) maples: ~49k oaks, ~17k maples. Evergreens
        keep the jacaranda sprigs as needles. Cards 1.35/1.25 m so leaves are real size; 230/190 cards.
      * Crown core shrunk and raised (0.5 x, 0.8 tall, +1.4 m) and more cards hang low; from under the tree
        the old core showed as a dark ball.
      * Cost: ~5.0M triangles at the Hume Hall view (4.2M before). If slow machines suffer, shrink the
        near-tree range in updateLOD (level 0 at d < 200) before cutting cards.
      * run.ps1 `web` step runs make_tree_textures.py, and export_web.py copies the six files.
- [x] Ground surfaces (2026-12-11): what each patch of campus ground is made of, with its own close-up look.
      * `scripts/classify_ground.py` -> data/imagery/ground_classes.png (3500 px, 0.4 m, over the 1400 m
        campus_summer square): R = 0 other, 1 grass, 2 asphalt, 3 concrete, 4 brick; G = nearest walkway
        direction (1..255 = 0..180 deg). Share: grass 28%, asphalt 14%, concrete 2.3%, brick 0.1%,
        other 56% (roofs and tree crowns: lidar nDSM > 2 m, where the photo can't tell).
        Rules: OSM parking/roads -> asphalt (roads drawn last, so crosswalks stay asphalt), footways/steps ->
        concrete (paving_stones -> brick, asphalt-surfaced -> asphalt); the photo keeps clearly green
        ground as grass; unmapped light grey -> concrete; dark grey within 8 m of a road -> asphalt;
        brick only for broad red-brown patches near walks (opening r=1.6 m, >= 40 m2, mean width >= 6 m);
        the warm summer colors made plain sidewalks pass the color test. Brick beats untagged footways
        drawn across a plaza. 5 x 5 majority vote at the end. Cheaney Plaza's pink circle is SE of the
        (46, 88) marker, centred about (56, 78).
      * `scripts/make_surface_textures.py`: concrete_detail.jpg (3 m tile, 1.5 m slabs, sawn joints) and
        brick_detail.jpg (1.6 m tile, 20 x 10 cm running bond); greyscale, means in surface_textures.json.
      * Viewer (photoMaterial): 4 nearest map cells blended, lookup jittered by smooth noise (+-0.26 m) so
        edges aren't 0.4 m steps; slabs/pavers turned to the walkway direction; detail fades 20-90 m.
        Asphalt pulled 75% toward grey and concrete 35% at every distance (the summer photo tints paving
        pink-brown). Off the map or "other": the old green -> grass, else asphalt guess.
      * Bug found on the way: all photo materials shared one compiled shader (three.js keys the cache by
        onBeforeCompile's source), so roofs ran the ground shader. Worked by luck until the ground shader
        read textures the roof material lacks. Fixed with customProgramCacheKey per layer count/detail.
      * Still to do: grass blades near the camera, benches/lamps from OSM. Concrete joints come out at mixed
        angles in broad paved areas where several paths meet (each cell follows its nearest path).
- [x] Curbs and crosswalks (2026-12-11, build_meshes.py; new materials `paint`, `curb` appended to MATERIALS):
      * Curbs on every inner road edge: face from the road (+0.30) to +0.46, a 15 cm top (sidewalk/photo),
        outer face down to ground - 0.05 (closes the floating road-sheet gap). None at the inner-zone cut,
        along parking lots (+1.5 m; flush) or within 1.6 m of where a path meets the road (curb ramps).
        132,510 tris. Curb faces export as flat concrete (kind 0); Blender gets a `curb` principled.
      * Crosswalks from raw OSM footway=crossing ways (processed paths keep osm_id, not the tag):
        unmarked / markings=no -> none; ladder* -> bars + edge lines; lines -> edge lines; other marked ->
        zebra bars (0.45 m bars and gaps, 3 m wide), white flat `paint` at +0.33, clipped to the road
        shrunk 0.4 m. 23 of the 25 marked crossings in the inner zone got paint.
- [x] Info cards and search (2026-12-12), from KSU's official campus map (map.kysu.edu, Concept3D map 2152):
      * data/official/ksu_map_entries.md: every entry's official number, name and published text, collected
        through that map's own search box (it has no export; scripted access to its data was refused by the
        permission check). 95 entries, 49 with text; 28 farm/aquaculture ones recorded by name only.
      * scripts/build_info_cards.py -> data/official/info.json: official categories, plus an explicit table tying
        24 entries to a 3D place ("place") and 15 to the nearest one ("near": fields -> Alumni Stadium, Sias
        walkway -> Hill Center, Clock Tower -> Blazer Library, ...); 56 search-only. export_web copies it.
      * Viewer: tag click / building list opens the card; search box (name > place/category > description words,
        all words must match) and a category browser; "Fly here" / "Fly to nearby ..."; link back to the official
        entry. All text inserted with textContent.
      * The text and photos belong to KSU: confirm reuse with University Relations before sharing the map publicly.
        Photos were not copied (the card links to the official entry instead).
- [x] Landmark positions (2026-12-12): build_info_cards.py POS table; 23 entries get a tag of their own (gold
      "mini" tags, shown within ~1.4 km in fly mode). Sources: OSM for the Whitney Young statue (artwork node),
      the amphitheater (amenity=theatre) and the Downtown Annex (building); the rest read off the official map:
      opening an entry there centres its pin at a fixed zoom (2.0 m per screen px, north up). Fitted on the
      statue + Jackson Hall + amphitheater, checked on Quattro Cavalli vs the 3 OSM flagpoles (2 m apart) and the
      housing pins vs OSM halls; chained from the LexArts horse and the track for the south side. Greek markers:
      9 overlapping pins around (36, 58), laid out in a 7 m ring (exact order unknown). Expect ~5-10 m error.
      Not placed: Softball Stadium, Crosswalk Tunnel, trails (lines), and the farm/aquaculture entries.
- [x] Grass blades (2026-12-11, web/main.js only): one InstancedBufferGeometry of clumps on a fixed 0.22 m
      grid, 36 m square (~27k clumps x 14 blades = ~380k triangles), recentred on the camera each frame;
      all placing is in the vertex shader (no rebuilds): stable per-cell jitter/yaw/height, blades only on
      surface-map grass or "other" (under crowns; mapped roads/paths stay bare), base on the terrain mesh's
      own triangles (4 m cells split SW-NE, H uploaded as an R32F texture), 6-14 cm tall, sway with the
      trees' breeze, shrink to nothing from 10 to 18 m out, off when the camera is > 45 m above ground.
      Color: summer photo (tex_cs tiles, LOD 1.5) x 1.4, 40% toward lawn green, 0.8 -> 1.5 base to tip.
      Photo-only color made dark tufts (aerial pixels mix in soil and baked shade). Double-sided blades
      keep the up normal on both faces (back faces otherwise went black).
      Off-map paths drawn over lawn (OSM misplaced) cover the blades with their raised sheet.

## Findings to act on later
- Heights: only 1 building has `height` and 19 have `building:levels`, so ~98% will be estimates (Rome was 86%).
  Stage 4 should hand-set heights for the 34 KSU campus buildings (floors x ~4 m), since they are the subject.
- Campus buildings are well named in OSM (Hathaway Hall, Jackson Hall, Blazer Library, Exum Center, Hill
  Student Center, ...) — good for landmark rules and labels.
- 983 buildings in ~19 km2 looks thin for a town; check at stage 5 whether Frankfort's residential areas
  are missing. If so, Microsoft / Overture building footprints could fill the gaps.
- OSM has only 16 trees: as in the guide, trees will come from canopy in the aerial imagery (stage 8).
- DONE 2026-12-10: anchor moved from the OSM campus centroid (open ground) to the center of the main
  building cluster, 38.2010, -84.8567, ground 235 m. test_bbox re-centered on it. DEM grid rebuilt (from the
  cached download) and checks re-passed. OSM layers are lon/lat, so they did not need re-running.
  The south farm buildings (~1 km S) now sit just outside the 900 m inner zone, so they stay plain blocks.
- The elevation picture confirms thin building coverage on the eastern and southern hills (houses missing).
- Some wastewater polygons appear twice (way + relation); exact-duplicate removal in stage 4 did not catch
  them (vertex order differs). Harmless; dedupe by overlap if they z-fight in Blender.
- Landmarks flagged `landmark: true` (Capitol, Old Capitol, Courthouse) need their own stage 9 treatment;
  the Capitol dome (~64 m) is not in the 22 m body height. 43 OSM `building:part` shapes are ignored so far.
- Stage 6 preview: the main road along the south edge of the core shows spiky edges where sidewalks
  drape over the road embankment. Judge it in the stage 7 Blender render before fixing (could be matplotlib
  sorting). Windows are flat panes; no balconies yet (Rome had them; few campus buildings need them).
- Stage 7 renders: the hero view shows the terrain simply stopping at the box edge on the horizon; stage 8's
  coarse imagery layer (and maybe a wider low-res terrain ring) should carry the ground to the horizon.
  All roofs are flat, which reads boxy on the houses until stage 9's pitched roofs.
  Topdown camera looks straight down, so its "up" vector is degenerate; check north is up once imagery is on.
- Stage 8 renders: NAIP colors read slightly blue-gray/desaturated (service's default stretch + plain blue
  world light); grade in stage 10. Trees are one ball-shaped model; real leaf textures/variants in stage 10.
  The horizon ends in a hard line at 60 km: needs atmosphere/haze in stage 10.
  A few false trees remain on non-building structures (e.g. near the pedestrian bridge over US-60).
- DONE 2026-12-10: lidar building heights. process_buildings.py now measures each footprint (shrunk 1 m) in
  the 1 m nDSM: height = median, and stores lidar_p90 / lidar_max for stage 9 roofs and domes. Lidar wins
  over everything except campus_heights.json entries with checked: true. 6,183 buildings (98.8%) measured;
  72 show nothing in the lidar (built after ~2020) and keep estimates. Old estimates kept as
  height_estimate/estimate_source. Errors of the old methods vs lidar: Microsoft ML 0.7 m, small 0.5 m,
  type 1.4 m, local 1.9 m, hand guesses 2.4 m (Blazer Library 13 -> 8 m, Chandler 17 -> 10.6 m,
  Shauntee 13 -> 7 m). Capitol body 24.9 m, lidar max 65.2 m = the dome top. Tallest: State Office
  Building 45.7 m. Because height = median, pitched-roof buildings are at mid-roof; stage 9 should
  split them into eave + ridge using lidar_p90.
- Stage 9 Capitol: the drum comes out tall (~24 m) and the dome small next to it; the real Capitol has a
  colonnaded drum and a larger dome. Tune add_dome proportions (or model it separately, as the guide did
  for the Colosseum) if the Capitol matters for a shot. Outer-zone houses keep flat roofs (as in the guide).
- Buildings tagged only `building=yes` with no type get a footprint-size height; downtown Frankfort
  blocks may read a little low. Revisit after the stage 5 check map.

## Credits (put these with any published render)
- Map data © OpenStreetMap contributors (ODbL). Building footprints: Overture Maps / Microsoft ML Buildings (ODbL).
- Imagery: NAIP 2024, USDA FSA (public domain); KyFromAbove Phase 3 3-inch, Commonwealth of Kentucky; via kyraster.ky.gov.
- Elevation and lidar: USGS 3DEP; KyFromAbove Phase 2 DSM/DEM.
- Sky: "Kloofendal 48d Partly Cloudy (Pure Sky)" by Greg Zaal and Jarod Guest, Poly Haven, CC0.
- Leaves and bark: from "Jacaranda Tree" by Rob Tuytel and Rico Cilliers, Poly Haven, CC0.
- Software: Blender, Claude Code. Method: Gizmo Labs, "Build any city in 3D with Claude Code and Blender".

## Campus boundary line (2026-12-13)

- `data/official/boundary.json`: two rings in local metres (main campus and a small detached parcel
  to the south-east). Traced from the campus illustration on the official map (map.kysu.edu id 2152)
  by thresholding a screenshot, then aligned by matching OpenStreetMap roads. About 10 m accuracy.
  It is the illustrated campus outline, not a surveyed property line. The farm is not included.
- `export_web.py` copies it to `web/data`; `main.js` ("campus boundary") draws a gold ground strip,
  a light wall and moving streaks, after tone mapping so the colour stays vivid.
- Where hidden it shows through only if the thing in front is within 30 m (trees); hills hide it. The north
  edge is at the foot of the bluff, about 80 m below campus, and used to show across the buildings.

## Official-map grounds and basemap selector (2026-12-13)
- `scripts/official_features.py` -> `data/official/features.json`: fields, track, courts, ponds, stadium
  details, Yellow Brick Road, amphitheatre, entrance arch and other small structures, traced by hand from
  map.kysu.edu (about 3 m accuracy). Outlines only; none of the university's artwork is copied.
- Compared against the official map, the campus building footprints already agreed. Roof and wall colors
  still follow the aerial photo and reference footage, not the illustration.
- Thorobred Hall (w1535579666) opened in 2023, after the lidar flight, so its lidar roof was the old
  hillside (a tall spike). It is now a flat-roofed 18 m block: buildings marked `checked` never take a lidar roof.
- `web/basemaps.js` + `scripts/make_basemap.py`: bottom-right selector (3D Campus, Base Map, Perspective View,
  Grayscale, Aerial with labels, Aerial Imagery).
- Not rebuilt: the Blender `.blend` scene and its renders still have the old Thorobred Hall shape.

### Thorobred Hall detail (2026-12-13)
- `building_specs.json` -> `_extras.pitched_roofs` (dark hipped roof, material `slate`) and `_extras.low_wings`
  (single-storey wings cut out of the five-storey footprint), both traced from the aerial photo.

## Loading screen (2026-12-14)
- `scripts/make_loading_horse.py` -> `web/horse.svg`: original galloping Thoroughbred in KSU colours, 8 drawings per 0.7 s stride.
  It is not the university logo; use the official mark only with KSU's permission.

## Find a Route (2026-12-14)
- `scripts/make_routes.py` -> `web/data/routes.json`: walking and driving network from OpenStreetMap.
- `web/route.js`: the panel (From/To, pick on map, swap, avoid stairs, walking speed), shortest paths and drawing.
- Times are estimates: no hills, signals, traffic or parking. "Avoid stairs" only skips ways OSM tags as steps;
  it is not an accessibility check (slopes and curbs are unknown).

## Name tags in walk mode (2026-12-14)
- The manifest's `buildings` (outline + roof height) pins each tag to the top of its building and hides tags
  behind hills or other buildings. Small landmarks are named only within about 90 m.
- "Behind the camera" is tested in view space: with the reversed depth buffer, projected z does not show it.

## Pedestrian walkway and removed trees (2026-12-14)
- `_extras.skywalk` in config/building_specs.json builds the Mary E. Sias walkway as one level structure
  (stair tower, enclosed span with green arch, open walks, columns, stair); signs are drawn by the viewer.
- `_extras.removed_trees` drops single trees that are not there; find_trees.py also drops any within 3 m of the walkway.
- The Blender renders have not been rebuilt since.

## Entrance gate (University Drive)

Modelled on the official KSU map's picture of it: two brick towers with walk-through openings, stone caps and
medallion discs, an arched green truss, two curved name walls in mulch beds with shrubs, median and sidewalks.
Positions are in `config/building_specs.json` `_extras.gate` (towers from lidar, ground plan from the 3-inch
photo); `add_gate` in build_meshes.py builds it and `gate_signs` in export_web.py places the lettering. The new
road and walk surfaces also cover the aerial photo's flattened image of the arch. Lamps inside the road and beds
are dropped. No university artwork is copied: the medallions are plain discs, the lettering plain type.

## Exum Center, entrance booth, Quattro Cavalli

Built by hand to match the official map's look (`_extras.exum`, `booth`, `quattro`; `add_exum`, `add_booth`,
`add_quattro` in build_meshes.py). Exum: flat blocks traced from the lidar, heights from the DSM, pale walls,
brick base and portico, canopy, west windows. Roof colour follows the official map (the aerial shows white
roofs). Quattro Cavalli is a statue, not a building: simplified horses on a plinth, court, flags and planting.
"Campus Police Station" and "Entrance Gate" tags were added in build_info_cards.py from the official map's labels.

## Cooperative Extension, Jordan Utility, Jordan Warehouse, gas pumps

Built by hand like the Exum Center (`_extras.coop`, `utility`, `warehouse`, `pumps`). The map data had the long
hall named as the R. H. Jordan warehouse; `rename` in config/campus_heights.json now makes it the James A. Jordan
Utility Building and gives the warehouse name to the block south of it, as the official map shows. The user's
"Gap Pump Station" was taken to be the gas pumps in the maintenance yard.

## Deck beside Jackson Drive

`_extras.deck` / `add_deck`: the white walled deck east of the Jordan Utility Building (level with the road),
the lower yard south of it, the stair booth and the walls by the utility building's side entrance.

## Whitney M. Young, Jr. Statue

`_extras.young` / `add_young`: the statue on its half-round court, four walled lawn terraces stepping down to
the drive and a stair on each side. The figure is a plain stand-in, not a copy of the sculpture. find_trees
keeps trees off the court and terraces.

## Kentucky Hall

`_extras.khall` / `add_khall`: three brick wings round a court, one hipped roof, seven gabled and four green
barrel-roofed dormers, the flat north-east wing, the court's entrance block, tower, gazebo and door canopies.

## Rufus Ballard Atwood Research Facility

`_extras.atwood` / `add_atwood`: the brown gable-roofed hall with pointed dormers and tall arched windows, the
flat-roofed north-west blocks, the two lower gabled wings at the north-east end and the two entrances. Renamed
from "Atwood Agricultural Research Facility" to the official map's name.

## Ann J. Hunter Hall

`_extras.hunter` / `add_hunter`: the four-storey flat-roofed brick slab with columns of windows, the tall stair
windows at the south-east end, the one-storey wing, its walled corner and the white entrance canopy.

## Jackson Hall

`_extras.jackson` / `add_jackson`: three brick storeys with a castle parapet, seven corner turrets, the square
entrance tower with its door and steps. The roof is flat, as drawn on the official map (the aerial photo shows
a low hipped roof behind the parapet).

## Paul G. Blazer Library

`_extras.blazer` / `add_blazer`: the north, east and south brick wings round the low triangular roof, the roof
lantern and two skylights, the south front with its white bays, arched entrance and round steps, and the glazed
rounded corner. The lettering over the entrance is left off.

## Bert T. Combs Hall

`_extras.combs` / `add_combs`: the four-storey flat-roofed brick block with columns of windows (shared with
Hunter Hall, `window_columns`), the south-west stair window, the entrance wing and the steps' handrails.

## James L. McCullin Hall and the Atwood Amphitheater

`_extras.mccullin` / `add_mccullin`: the gabled four-storey brick hall with rows of windows, the gabled
entrance bay with its canopy and steps, and roof vents. `_extras.amph` / `add_amphitheater`: the round stage
with its curved colonnade, eight rows of stone seating on the lawn bank and the low brick wall. No scattered
trees or furniture inside `amph.clear`.

## George Washington Carver Hall and Annex

`_extras.carver` / `add_carver` (one OSM footprint, w426404487): the three-storey hall with its rear bay,
door bays, rooftop units and skylights; the two-winged Annex with its diamond skylights and roof plant; the
connecting corridor. The Annex has its own card position in `build_info_cards.POS`.

## Chandler, Hume, Academic Annex, Bell Gym, Betty White, Hill Student Center

`_extras.chandler|hume|annexac|bell|betty|hill` and the matching `add_*` functions in `build_meshes.py`
(shared helpers `entrance`, `exposed`). New materials `graystone`, `copper`. The Academic Annex is not on the
official map: modelled from the aerial photo and lidar only.

## Hathaway, Bradford, Shauntee, ASB, Welcome Center

`_extras.hathaway|bradford|shauntee|asb|wood` and the matching `add_*` functions. New materials `precast`,
`pebble`. Terrace and block heights are lidar. Hathaway's outside stair on the west side is not modelled.
The Welcome Center marker moved to the middle of the house (`build_info_cards.POS`).

## Young Hall, Thorobred Hall, The Halls, Jones Field House, High Tunnel complex

`_extras.younghall|thorobred|halls|jones|tunnels` and the matching `add_*` functions; new materials
`metalroof`, `film`. Thorobred's height is the hand-checked one: lidar and terrain predate the building.
All four hoop houses are covered, as on the official map (the aerial photo shows the third as a bare frame).
"South Campus Utility Hub" is not on the official map or in OpenStreetMap: not modelled.

## South campus labels

Positions in `build_info_cards.POS`/`LABEL_Z`, read from the official map's "Building Labels" layer (about 0.9 m
per screenshot pixel, checked against two footprints). "Stable Club Complex" is only on that layer, so it is an
added card. The stadium's building tag reads "Alumni Stadium Complex" (`TAG_NAMES` in web/main.js).

## Hillcrest, Historic Spring House, Aquaculture Production & Technology Lab (official map)
- add_president (o1c58e560-fdb): tile gables, columned porch, chimneys, tall bays. Plan and heights from the aerial photo and lidar.
- add_aqualab (oe00a4933-ad6): green sheds, white ribbed roofs, silo, container, green shed. Heights from lidar.
- add_springhouse (`_extras.spring`): size and roof are estimates (hidden by trees in the aerial photo). It replaces the
  old octagon stand-in in official_features.py. A clearing (`_extras.spring.clear`) keeps it visible.
- Hillcrest has its own label (not an official-map card). Footprint od1f6572f-3ac, the curved house south-east of it, is unchanged.
- Blender renders not rebuilt.

## Aquaculture yard and sports labels (official map)
- add_aquasite (`_extras.aquasite`): Pole Barn, arched Classroom, Nutrition Laboratory, Fish Hatchery Building, two sheds.
  Plan and heights from lidar; colours and roof style from the official map. The 3-inch aerial photo ends north of them.
- Aquaculture Research Facility = the research ponds and round tanks, traced in official_features.py (not surveyed).
- `_extras.aquasite.clears` keeps false lidar "trees" off the roofs and ponds.
- Labels added: the five above, Track, Tennis Complex, Football Practice Fields. Blender renders not rebuilt.

## Alumni Stadium detail (user's official-map screenshot)
- Field, apron, numbers, hash marks, team areas, parking stalls, walks, flag: official_features.py ("stadium").
  The midfield horse head is our own simple drawing, not the university mark.
- add_fieldhouse (w1112574287) and add_grandstand (w1112574288): look from the official map, height from lidar.
- basemaps.js: lettering takes its own colour and sits above the draped turf; imported as basemaps.js?v=2
  (raise the number after editing it).

## Baseball field and Stable Club Complex (official map)
- add_ballpark (`_extras.ballpark`): dugouts, backstop, press box, bleacher, cages, shed, fence, flag. Positions read
  from the official map (approximate). add_stableclub (`_extras.stableclub`): teal hall with arched windows.
- Infield grass and mound use their own kinds in basemaps.js so they draw above the dirt.
- New label: Football Field Complex. The Alumni Stadium tag stands on the grandstand (TAG_SPOTS in main.js).

## Red Barn and Motor Pool (user's official-map screenshot)
- Both sit behind the Welcome Center (OSM ocf9ea21c-18c and w1389553386). add_redbarn / add_motorpool in build_meshes.py,
  `_extras.redbarn` / `_extras.motorpool`; new material "barnred". The asphalt yard is an approximate polygon in official_features.py.
- Cards "Red Barn" and "Motor Pool" are label-only entries added to ksu_map_entries.md.

## Roy M. Chappell Community Education Center
- add_chappell (`_extras.chappell`, OSM w817613561): brick below a white band, siding above, hipped roof, gable-fronted entrance bay.
  Look read from the official map's own photo and the 3-inch aerial; nothing copied from the photo.

## Vector illustration map
- `python scripts/make_vector_map.py` -> output/KSU_Campus_Vector_Map.svg (pure paths/text, no raster). Same data as the 3D map.
  Text uses system fonts (Segoe UI/Arial); open in Illustrator/Inkscape and outline the text if fonts must be fixed for print.

## 3D vector map
- `python scripts/make_vector_3d.py` -> output/KSU_Campus_3D_Vector_Map.svg: fixed oblique camera, lidar terrain facets, draped roads/lawns/fields,
  extruded buildings with lit walls, shadowed trees, painter's-algorithm depth sort. No raster images. Hand-built roofs are simplified to extruded footprints.

## Brick texture from the user's photo
- data/textures_user/brick_source.png -> scripts/make_brick_texture.py -> seamless wall_brick_{diff,nor_gl,rough}.jpg + brick_meta.json (2.1 m tile, linear mean).
  export_web.py uses them in place of the Poly Haven brick and also textures the hand-built red walls (gymbrick, gatebrick, barnred).
  Buildings keep their own red colour; the photo supplies the brick pattern, mortar relief and roughness.

## Official-map building look
- Roofs from the aerial photo are now a clean light grey-lilac (photoMaterial `official: true` in main.js), like the official map's roofs.
  Hand-built roofs keep the colours matched to the official map earlier.
- Brick walls: make_brick_texture.py CLEAN = 0.5 pulls the photo towards its mean colour and weakens the relief, so the courses stay but the wall reads clean.

## Official-map photos in the description boxes
- `scripts/import_official_photos.py` crops the first gallery photo of 41 buildings and landmarks from screenshots of
  map.kysu.edu (raw captures in `data/official/photos_raw/`) into `web/data/photos/*.jpg` and writes `web/data/photos.json`
  (card name -> file). `openCard` in main.js shows the photo with the credit "Photo: Kentucky State University (map.kysu.edu)".
- Places whose official page only has the "Photos coming soon" picture have no photo (Tennis Complex, Track, Goat Barn...).
- The photos belong to KSU: get permission before reusing them beyond a class/portfolio presentation.

## North arrow and scale bar
- `#mapkit` (north arrow, top right) and `#scalebar` (bottom middle) in index.html; `updateMapKit()` in main.js turns the
  arrow with the camera heading and picks a round scale length from the metres-per-pixel at the view target.

## Crosswalk Tunnel (under East Main Street)
- `_extras.crosswalk_tunnel` in config/building_specs.json + `add_crosswalk_tunnel` in build_meshes.py: the road hides the tunnel,
  so only its two ends are built as the official map draws them: a walled ramp (south, OSM w444871186 end) and a stair with a
  back wall (north, steps w884001877). New materials `pinkwall`, `tunneldark` (MATERIALS, export_web.py, blender/build_scene.py).
- The "Crosswalk Tunnel" card now has a map tag (POS in build_info_cards.py).

## Walking Trails toggle
- "Walking Trails" button in the Mode row (like Labels, remembered in localStorage `ksu-map-trails`) shows/hides footprint pins.
  `scripts/make_trail_pins.py` writes web/data/trail_pins.json from the 45 markers of the official map's Walking Trails category
  (read from its live marker positions through the page's `c3dMapInterface.getLatLngFromPoint`, then to local metres):
  32 Campus Trail, 12 Thorobred Trail, 1 Crosswalk Tunnel. A pin opens that trail's card. Pins sit under the menu panels (z-index 1).

## Cars removed from the ground photo
- `scripts/remove_vehicles.py` (run.ps1 step `vehicles`, after `summer`) cleans data/imagery/campus_summer.jpg inside the KSU boundary.
  Parking lots and service drives (minus buildings, grass islands): everything that isn't bare asphalt (cars, shadows, stall lines)
  is replaced. All other roads: only car-sized blobs (2.5-32 m2) are replaced, so lane lines, crosswalks and tree shadows stay.
  A replaced pixel gets the smoothed colour of the bare asphalt around it (pavement brightness tracked campus-wide so tiles agree),
  mid-scale brightness variation measured from that asphalt, and fine grain sampled from real asphalt pixels.
  Light concrete plazas are skipped. The original is kept as campus_summer_raw.jpg (`--restore` puts it back); a rerun starts from it.
  Not handled: vehicles on gravel/concrete yards (Motor Pool, farm), on grass, and light cars on light roads. Re-run export_web.py after.
  Light concrete lots (Betty White, The Halls) get car-sized blobs replaced, never a full repaint, so stall lines and joints survive.
  Lots missing from OpenStreetMap are listed in EXTRA_LOTS inside the script (local metres); add a polygon there for any lot still showing cars.
  Known leftovers: white cars on light concrete, a few cars in shaded gravel lots, cars on grass.
