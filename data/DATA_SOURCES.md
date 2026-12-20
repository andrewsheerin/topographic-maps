# Data Sources

*One entry per dataset, added in the same commit that adds the data. See
`.claude/rules/science-integrity.md` → Dataset provenance.*

No datasets are committed to `data/` — inputs are fetched live per request, or (TIGER) fetched
once by a script into a gitignored file. These entries document the sources so their CRS, units,
and licenses are on the record.

## OpenTopography DEMs

- **File(s):** none committed; fetched per request as GeoTIFF (`core/dem.py`), cached without
  expiry under `data/cache/dem/` (gitignored), processed in memory.
- **Source / citation:** OpenTopography API — `/API/usgsdem` (USGS products) and `/API/globaldem`
  (global products). https://portal.opentopography.org/
- **Version / retrieved:** per request, at run time. Requires `OPEN_TOPO_API_KEY`.
- **License / terms:** varies by product — USGS 3DEP: public domain; Copernicus GLO-30/90 (COP30/
  COP90): ESA/Copernicus terms; SRTM/NASADEM: NASA; AW3D30: JAXA. Confirm the specific product's
  terms before redistributing outputs.
- **CRS / datum:** delivered in EPSG:4326 (WGS84); reprojected explicitly to the polygon's UTM zone
  in `core/dem.py` before any metric operation.
- **Temporal coverage:** product-dependent (single-epoch DEMs).
- **Units:** elevation in metres.
- **Nodata convention:** preserved through reprojection; masked to NaN on read (never silently
  filled). See `read_dem`.
- **Derived from / lineage:** primary (upstream provider via OpenTopography).
- **Known limitations / uncertainty:** vertical accuracy and resolution vary by product;
  `dem_to_mesh` rejects relief > `RELIEF_SANITY_MAX_M` as a likely unit/CRS error.

## USGS 3DEP 1/3 and 1 arc-second, direct from AWS (`USGS10m_aws`, `USGS30m_aws`)

- **File(s):** none committed; the window the area needs is read over HTTPS from the public
  1°×1° cloud-optimized GeoTIFFs (`core/dem.py`, `constants.DIRECT_DEM_SOURCES`) and cached
  as a GeoTIFF under `data/cache/dem/`.
- **Source / citation:** U.S. Geological Survey, 3D Elevation Program (3DEP) seamless DEMs,
  `prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/{13|1}/TIFF/current/<tile>/`.
- **Version / retrieved:** the "current" seamless layer at run time (Newport tile dated
  2026-08-24 when first fetched 2026-12-01); the cached copy's date thereafter.
- **License / terms:** public domain (US federal government work). Attribution written anyway.
- **CRS / datum:** EPSG:4269 (NAD83) geographic, NAVD88 heights; reprojected explicitly to the
  area's UTM zone in `prepare_grid`.
- **Temporal coverage:** mixed source vintages; lidar-derived where lidar exists (all of RI).
- **Units:** metres. **Nodata:** the tiles' own nodata value, masked to NaN before resampling.
- **Derived from / lineage:** primary. Same product as OpenTopography's `USGS10m`/`USGS30m`.
- **Known limitations / uncertainty:** vertical accuracy varies with the source lidar or
  photogrammetry; tiles over open ocean don't exist (skipped); the bucket layout is the one the
  National Map download links use, verified live, not documented on a citable page.

## Copernicus DEM GLO-30, direct from AWS (`COP30_aws`)

- **File(s):** as above, from `copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_<tile>_DEM/`.
- **Source / citation:** ESA Copernicus DEM GLO-30 (TanDEM-X derived), AWS Open Data registry.
- **Version / retrieved:** the bucket's current release (2022 files) at run time; cached after.
- **License / terms:** free with attribution under the Copernicus DEM licence: "© DLR e.V.
  2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the
  European Union and ESA". The app writes a short attribution line.
- **CRS / datum:** EPSG:4326 horizontal, EGM2008 heights; reprojected explicitly to UTM.
- **Temporal coverage:** 2011–2015 acquisitions, edited.
- **Units:** metres. **Nodata:** the tiles' own value, masked to NaN before resampling.
- **Derived from / lineage:** primary. Same product as OpenTopography's `COP30`.
- **Known limitations / uncertainty:** a surface model (canopy and buildings included); LE90
  < 4 m absolute vertical (specification); some countries withheld at 30 m; noisy over water
  (why lakes flatten to a percentile plane, F-22).

## US Census TIGER county subdivisions (place picker)

- **File(s):** `data/tiger/subdivisions.gpkg`, layers `subdivisions` + `states` (gitignored;
  regenerate with `backend/scripts/fetch_tiger_subdivisions.py`).
- **Source / citation:** US Census Bureau, Cartographic Boundary Files 2023 — County Subdivisions
  (1:500,000), per-state `cb_2023_<FIPS>_cousub_500k.zip`; county names joined from
  `cb_2023_us_county_500k.zip`; state outlines (F-14) from `cb_2023_us_state_500k.zip`
  (all under `www2.census.gov/geo/tiger/GENZ2023/shp/`).
- **Version / retrieved:** 2023 vintage; retrieval date printed by the fetch script run.
- **License / terms:** public domain (US federal government work).
- **CRS / datum:** reprojected to EPSG:4326 (WGS84) by the fetch script; served as-is.
- **Temporal coverage:** 2023 boundary vintage.
- **Units:** geographic degrees; the picker's `area_km2` is an approximate bbox area
  (display-only, equirectangular km-per-degree factors in `core/places.py`).
- **Nodata convention:** water-only pseudo-subdivisions (`ALAND == 0`) and "County subdivisions
  not defined" filler records are dropped by the fetch script — they are not selectable areas.
- **Derived from / lineage:** `fetch_tiger_subdivisions.py` downloads, filters, joins county
  names, reprojects, and writes the GeoPackage; fully regenerable from that script.
- **Known limitations / uncertainty:** 1:500k generalized boundaries (not parcel-accurate);
  county subdivisions are real town/township governments in ~20 strong-MCD states but
  statistical Census County Divisions elsewhere. Approach ported from swpt-app (F-79/D-28),
  which chose subdivisions over TIGER Places to avoid unincorporated gaps.

## OpenStreetMap features (Overpass): roads, water, buildings, green space

- **File(s):** none committed; fetched per generation in ONE Overpass query (`core/osm.py`),
  the raw JSON cached for 7 days under `data/cache/osm/` (gitignored).
- **Source / citation:** OpenStreetMap contributors, via the Overpass API
  (endpoints in `constants.OVERPASS_ENDPOINTS`; identifying User-Agent per OSM policy).
- **Version / retrieved:** live at run time (current OSM data), or the cached copy's date.
- **License / terms:** ODbL 1.0 — attribution "© OpenStreetMap contributors" required; share-alike
  applies to derived databases. The app shows the attribution and writes it into every export
  (3MF metadata, STL header).
- **CRS / datum:** returned in EPSG:4326 (WGS84); reprojected to the terrain's UTM zone before
  buffering/clipping/rasterizing.
- **Temporal coverage:** current snapshot at fetch time.
- **Units:** geographic degrees (source); metres after UTM reprojection. Carve widths/depths and
  part dimensions are print millimetres. Building heights: metres from the `height` tag (`ft`
  converted at 0.3048 m/ft), else `building:levels` × 3.0 m, else 6.0 m (D-9, PROPOSED).
- **Nodata convention:** n/a (vector). An untagged height is a *default*, counted and reported
  per model (`height_sources`), never silent.
- **Derived from / lineage:** primary. Tag selections: roads `highway` ∈ `constants.ROAD_WIDTHS_MM`;
  lakes `natural=water` + `water` ∈ lake|reservoir|pond (ways and multipolygon relations);
  waterways `waterway` ∈ river|stream|brook (optionally named only, F-31); buildings `building=*`
  (not `no`) ways and multipolygon relations; green space `constants.GREEN_SPACE_TAGS` (D-10).
- **Known limitations / uncertainty:** OSM completeness varies by area (heights especially: most US
  buildings carry no `height` or `building:levels`); dense polygon rings are thinned to keep
  Overpass queries within timeout; multi-part areas are queried by their convex hull and clipped
  back. Overpass public servers are rate-limited and sometimes slow (40–80 s per call seen
  2026-12-01), which the cache mitigates on repeats.

## Cache (`data/cache/`, gitignored)

- Raw downloaded inputs keyed by a hash of the request: `dem/` (GeoTIFF bytes, no expiry — DEM
  products are static) and `osm/` (Overpass JSON, 7-day TTL, `constants.OSM_CACHE_TTL_S`).
  Delete the folder to force fresh downloads. Nothing derived is cached.
