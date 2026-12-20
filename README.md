# Topo Maps

**A place, printed.** Pick a town, draw a box on a mountain, or upload a boundary. Topo Maps
pulls the elevation data and the OpenStreetMap features for it and turns them into a
multicolour 3D print: the terrain, the water, the roads, the parks and the buildings, each its
own named part for its own filament. You see the model on a print bed in the browser,
recolour it live by feature or by elevation band, and export a 3MF for Bambu Studio (or a
single-colour STL).

![Newport, Rhode Island on the print bed](project-management/reports/topics/2026-12-01-topo-rebuild-light-model-elevation.png)

## What it does

- **Area:** draw a polygon, rectangle, square or circle; place an exact square around a GPS
  point; pick any US town or state (Census boundaries); or upload a shapefile or GeoJSON.
- **Elevation:** USGS 3DEP 10 m / 30 m (US) and Copernicus GLO-30 (worldwide), read straight
  from the public cloud tiles with no API key. The OpenTopography products (SRTM, NASADEM,
  ALOS, COP90) are there too if you have a key.
- **Layers:** sea, lakes and streams (flattened and recessed, printed flush in the water
  colour), an ocean rim a few millimetres wide along the coast that stops at land borders,
  roads by class with print widths you set, buildings with heights from OSM tags,
  parks and woods.
- **Size:** the longest side in millimetres, exact; or a straight-edged rectangle or square of
  exact dimensions. Vertical exaggeration, base thickness, and an auto detail setting that
  lands grid cells at one extrusion line.
- **Viewer:** the parts on a 256 or 180 mm bed with mm rulers and a FRONT marker. Colour by
  feature or by elevation bands, edit colours live, hide parts, see the filament count and a
  print check.
- **Export:** a 3MF with named, coloured parts (Bambu Studio loads it as one object with
  several parts, one filament each) and a plain STL. Both are validated watertight and to
  size before they leave the app.

## Run it

Backend: Python 3.11+ with the geospatial stack; frontend: Node 18+.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r backend/requirements.txt   # Windows
# .venv/bin/python -m pip install -r backend/requirements.txt    # macOS / Linux
npm ci --prefix frontend

# The US town picker needs the Census boundaries once (about 75 MB):
.venv/Scripts/python backend/scripts/fetch_tiger_subdivisions.py

# Two terminals:
.venv/Scripts/python -m uvicorn main:app --app-dir backend --port 8020 --reload
npm run dev --prefix frontend          # http://localhost:5173
```

On Windows, `startup.bat` does all of that. For a single process, `npm run build --prefix
frontend` and the backend serves the app at http://127.0.0.1:8020.

No API key is needed for the default elevation sources. To use the OpenTopography products,
copy `.env.example` to `.env` and set `OPEN_TOPO_API_KEY`.

## How it works

```
area (WGS84) ──► DEM tiles (AWS / OpenTopography)  ─┐  in parallel, cached under data/cache/
             └─► one Overpass query: roads, water, buildings, parks ─┘
                                 │
                 one GDAL warp to the area's UTM zone, nodata as NaN
                                 │
      features on the grid: lake planes, sea, stream V-profiles, road trenches,
      park recesses (deepest wins), building footprints with heights
                                 │
      heightfield solids, one per part: terrain · water · roads · parks · buildings
                                 │
          viewer payload ─── 3MF (named, coloured parts) ─── STL
```

The whole thing is a grid: the DEM is the vertex grid, every feature is a mask or a depth
field on it, and every printable part is a "heightfield solid" (cells, a top surface, a
bottom surface, walls) built by one vectorized routine. That is what keeps a 1.5-million-face
town model at a few seconds, and what will let the grid be cut into tiles later.

Print size is exact: the scale is computed from the extent the mesh actually spans, so a
200 mm target prints 200.0 mm (an earlier version printed (n−1)/n of it). Relief is
elevation times your exaggeration at the same millimetres-per-metre as the plan, so the
vertical scale is honest and stated.

## Layout

```
backend/
  constants.py      every domain number, with its source
  core/dem.py       download (cached), warp, mask
  core/osm.py       the one Overpass query and its parsing
  core/features.py  water, roads, parks, buildings on the grid
  core/solids.py    the heightfield-solid builder, clean-edge clip
  core/model.py     parts, colouring, STL/3MF export
  core/threemf.py   multi-part 3MF writer and reader
  core/pipeline.py  orchestration; core/jobs.py background jobs
  api/              FastAPI routers (thin)
  tests/            exact size, vertical scale, watertight parts, carving, heights, round trips
frontend/src/
  components/ModelStage/viewer.js   the three.js scene (bed, rulers, band shader)
  components/panel/                 Area · Layers · Size · Colours · Export
  styles/tokens.css                 the design tokens, light and dark
```

Health check: `python verify.py` (ruff, pytest, eslint, project docs). Timing on a reference
area: `backend/scripts/bench_newport.py`.

## Data and attribution

Elevation: USGS 3DEP (public domain); Copernicus DEM © ESA / Airbus (Copernicus licence);
OpenTopography for the other products. Features: © OpenStreetMap contributors (ODbL).
Boundaries: US Census Bureau (public domain). Map tiles in the app: OpenTopoMap (CC-BY-SA),
OpenStreetMap, Esri. The app shows the attribution for what it used and writes it into every
export. Details in `data/DATA_SOURCES.md`.

## Status

Built for the author's own printing (a Bambu printer with an AMS). Tiles, puzzle pieces and
frames are deliberately left for a later pass; the grid pipeline is ready for them.
