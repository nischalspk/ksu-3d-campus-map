<#
KSU 3D campus map: the whole pipeline, stage by stage (stands in for the guide's Makefile).

  .\run.ps1                 # everything, skipping cached downloads
  .\run.ps1 scene render    # only some steps, in pipeline order
  .\run.ps1 -List           # show the steps

Downloads are cached in data/raw, data/dem, data/imagery, data/lidar; delete a file (or run the
script directly with --force) to fetch it again.
#>
param([string[]]$Steps, [switch]$List, [string]$Blender = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Py = "python"

# name, description, command (run from the project root)
$Pipeline = @(
  @("osm",       "2  OpenStreetMap download + layers",       { & $Py scripts/fetch_osm.py --area bbox; & $Py scripts/split_layers.py --area bbox }),
  @("overture",  "2c Microsoft/Overture footprints",        { & $Py scripts/fetch_overture.py --area bbox }),
  @("dem",       "3  lidar ground grid + check",            { & $Py scripts/fetch_dem.py --area bbox --cell 2; & $Py scripts/check_dem.py --area bbox }),
  @("imagery",   "8a aerial layers + lidar surfaces",       { & $Py scripts/fetch_imagery.py --area bbox }),
  @("grade",     "8a NAIP de-haze + white balance",         { & $Py scripts/grade_imagery.py }),
  @("rings",    "8  horizon terrain rings",                { & $Py scripts/fetch_dem_rings.py --area bbox }),
  @("buildings", "4  heights (lidar) + local meters",       { & $Py scripts/process_buildings.py --area bbox }),
  @("roofphoto", "9b roofs moved onto footprints in photo", { & $Py scripts/fix_roof_lean.py }),
  @("summer",    "8c sharp summer ground over campus",      { & $Py scripts/pansharpen_ground.py }),
  @("vehicles",  "8d parked cars removed from the ground photo", { & $Py scripts/remove_vehicles.py }),
  @("check",     "5  check map",                           { & $Py scripts/check_map.py --area bbox }),
  @("meshes",    "6+9 meshes, roofs, landmarks",            { & $Py scripts/build_meshes.py --area bbox }),
  @("ground",    "7  flat-color ground texture",            { & $Py scripts/paint_ground.py --area bbox }),
  @("trees",     "8b trees from lidar canopy",              { & $Py scripts/place_props.py --area bbox; & $Py scripts/find_trees.py --area bbox }),
  @("assets",    "10 Poly Haven sky + leaf textures (CC0)", {
      $d = "data/assets/polyhaven"; New-Item -ItemType Directory -Force $d | Out-Null
      $base = "https://dl.polyhaven.org/file/ph-assets"
      foreach ($f in "HDRIs/hdr/4k/kloofendal_48d_partly_cloudy_puresky_4k.hdr",
                     "Models/jpg/2k/jacaranda_tree/jacaranda_tree_leaves_diff_2k.jpg",
                     "Models/png/2k/jacaranda_tree/jacaranda_tree_leaves_alpha_2k.png",
                     "Models/jpg/2k/jacaranda_tree/jacaranda_tree_leaves_nor_gl_2k.jpg",
                     "Models/jpg/2k/jacaranda_tree/jacaranda_tree_trunk_diff_2k.jpg",
                     # wall textures: 2k for Blender, 1k for the browser map
                     "Textures/jpg/2k/brick_wall_09/brick_wall_09_diff_2k.jpg",
                     "Textures/jpg/1k/brick_wall_09/brick_wall_09_diff_1k.jpg",
                     "Textures/jpg/1k/brick_wall_09/brick_wall_09_nor_gl_1k.jpg",
                     "Textures/jpg/1k/brick_wall_09/brick_wall_09_rough_1k.jpg",
                     "Textures/jpg/2k/beige_wall_001/beige_wall_001_diff_2k.jpg",
                     "Textures/jpg/1k/beige_wall_001/beige_wall_001_diff_1k.jpg",
                     "Textures/jpg/1k/beige_wall_001/beige_wall_001_nor_gl_1k.jpg",
                     "Textures/jpg/1k/beige_wall_001/beige_wall_001_rough_1k.jpg",
                     "Textures/jpg/2k/stone_brick_wall_001/stone_brick_wall_001_diff_2k.jpg",
                     "Textures/jpg/1k/stone_brick_wall_001/stone_brick_wall_001_diff_1k.jpg",
                     "Textures/jpg/1k/stone_brick_wall_001/stone_brick_wall_001_nor_gl_1k.jpg",
                     "Textures/jpg/1k/stone_brick_wall_001/stone_brick_wall_001_rough_1k.jpg",
                     # close-range ground detail for the browser map
                     "Textures/jpg/1k/grass_ground/grass_ground_diff_1k.jpg",
                     "Textures/jpg/1k/asphalt_01/asphalt_01_diff_1k.jpg") {
        $out = Join-Path $d (Split-Path $f -Leaf)
        if (-not (Test-Path $out)) { curl.exe -sSfL -A "campus-3d-map-builder/0.1" -o $out "$base/$f" }
      } }),
  @("sun",       "10a sun from photo shadows",              { & $Py scripts/measure_sun.py --area bbox }),
  @("scene",     "7-10 Blender scene (.blend)",             { & $Blender --background --factory-startup --python-exit-code 1 --python scripts/blender/build_scene.py -- --area full }),
  @("web",       "browser map: sky + tiles into web/data",  {
      & $Blender --background --factory-startup --python-exit-code 1 --python scripts/blender/export_sky.py
      & $Py scripts/make_tree_textures.py
      & $Py scripts/make_surface_textures.py
      & $Py scripts/classify_ground.py
      & $Py scripts/street_furniture.py --area bbox
      & $Py scripts/build_info_cards.py
      & $Py scripts/official_features.py
      & $Py scripts/make_basemap.py
      & $Py scripts/make_routes.py
      & $Py scripts/export_web.py
      if (-not (Test-Path web/node_modules/three)) { Push-Location web; npm install --no-audit --no-fund; Pop-Location } }),
  @("serve",     "open the browser map at localhost:8080",  { Start-Process "http://localhost:8080"; & $Py -m http.server 8080 --bind 127.0.0.1 --directory web }),
  @("render",    "test frames, all cameras, 960 px",        { & $Blender --background data/blend/ksu_full.blend --python-exit-code 1 --python scripts/blender/render_test.py -- --cams hero hero_south campus capitol atwood hunter topdown --res 960 --samples 32 --tag test }),
  @("final",     "final frames, 4K",                        { & $Blender --background data/blend/ksu_full.blend --python-exit-code 1 --python scripts/blender/render_test.py -- --cams hero_south campus capitol hero atwood hunter --res 3840 --samples 64 --tag final_4k })
)

if ($List) { $Pipeline | ForEach-Object { "{0,-10} {1}" -f $_[0], $_[1] }; return }
$names = $Pipeline | ForEach-Object { $_[0] }
if (-not $Steps) { $Steps = $names | Where-Object { $_ -notin "final", "serve" } }
foreach ($s in $Steps) { if ($names -notcontains $s) { throw "unknown step '$s'; use -List" } }

Push-Location $Root
try {
  foreach ($p in $Pipeline) {
    if ($Steps -notcontains $p[0]) { continue }
    Write-Host "== $($p[0]): $($p[1])" -ForegroundColor Cyan
    & $p[2]
    if ($LASTEXITCODE -ne 0) { throw "step $($p[0]) failed (exit $LASTEXITCODE)" }
  }
} finally { Pop-Location }
