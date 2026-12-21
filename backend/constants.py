"""Domain constants and factors for terrain, feature and print processing.

Every value here is a domain assumption. Per `.claude/rules/science-integrity.md`
these belong to the author (PhD environmental engineer): values marked
"user-provided" are theirs verbatim; values marked PROPOSED (D-n) were chosen
provisionally during the 2026-12-01 rebuild and wait for confirmation in
`project-management/DECISIONS.md`. Sources are named inline.
"""

# --- Units ---------------------------------------------------------------

# Millimetres per metre. Exact by definition.
METERS_TO_MM = 1000.0

# Metres per international foot. Exact by definition (1959 agreement). Used
# only to read OSM `height=… ft` tags.
FEET_TO_M = 0.3048

# --- Road classes (carve widths and depth) -------------------------------

# OSM `highway` classes the app carves, with the print width (mm) per class
# and one shared depth; the UI's class list (`frontend/src/lib/settings.js`,
# ROAD_CLASSES) must name the same classes, because only these are carved.
# Andrew asked for thinner roads, about 0.5 mm, and left the values to
# Claude (2026-12-11, D-1, confirmed 2026-12-14): the minor classes sit at
# 0.5 mm, just above the 0.42 mm floor, with a small step up for major roads.
# Depth 0.4 mm is two 0.2 mm layers, the same as parks and streams.
# `unclassified` (a minor through road; the Goat Island causeway in Newport)
# joined on 2026-12-20 (F-61) at the minor width.
ROAD_WIDTHS_MM = {
    "motorway": 0.8,
    "trunk": 0.7,
    "primary": 0.6,
    "secondary": 0.5,
    "tertiary": 0.5,
    "unclassified": 0.5,
    "residential": 0.5,
}
ROAD_DEPTH_MM = 0.4

# Where road buffers overlap (junctions), the DEEPEST carve wins; depths do
# not add up (D-2; Andrew 2026-12-14: stands, to be confirmed after a test
# print; matches the carve plan's documented contract).

# Sanity caps applied to per-request carve params to reject absurd input.
# Source: original app author defaults.
CARVE_WIDTH_CAP_MM = 50.0
CARVE_DEPTH_CAP_MM = 20.0

# --- Water: sea, lakes, streams (F-22, F-28, F-33) -----------------------

# Lake/sea-surface recess below the flattened plane, print mm.
# Source: user-provided 2026-09-03.
WATER_RECESS_MM = 0.6

# Stream carve widths per OSM waterway class and shared depth, print mm —
# real stream widths are far below one extrusion width at print scale, so
# print-mm values are used instead. Wider classes = downstream, so streams
# taper toward the headwaters (F-28 W-4). Source: user-provided 2026-09-03.
STREAM_WIDTHS_MM = {
    "river": 1.6,
    "stream": 1.0,
    "brook": 0.6,
}
STREAM_DEPTH_MM = 0.4

# V-profile cross-section for stream carves (F-28 W-3): (width_fraction,
# depth_fraction) rings applied shallow-to-deep. Source: user-provided
# 2026-09-03.
STREAM_PROFILE = ((1.00, 0.35), (0.60, 0.70), (0.30, 1.00))

# Anti-aliasing factor for the stream carve (F-28 W-2): the buffer is
# rasterized on a grid this many times finer than the working DEM, then
# area-averaged back to a fractional depth. Source: user spec 2026-09-03.
STREAM_AA_FACTOR = 4

# Minimum renderable feature width, print mm: one extrusion line of a 0.4 mm
# nozzle. Stream and road widths below max(cell size, this) are clamped
# (F-28 W-5; extended to roads in the rebuild, kept under D-1).
# Source: user-provided 2026-09-03.
EXTRUSION_LINE_WIDTH_MM = 0.42

# Ocean threshold, metres (F-33): cells at or below this flatten to a
# recessed sea plane and join the water part. Source: user-confirmed
# 2026-09-04.
SEA_LEVEL_MAX_M = 0.5

# Ocean rim (F-53): a band of sea this wide, print mm, around the area's
# coastal edges, flat at sea level and part of the Water part. Starting
# value from the 2026-12-11 brief (Newport ornaments); a print-design
# choice, editable in the UI.
RIM_WIDTH_MM = 2.0
# Smoothing of the rim's outer edge, as a multiple of the rim width: the
# area is grown by (1 + this) x width, then shrunk back by this x width
# (a morphological closing), so the edge doesn't trace every pier and cove.
# A print-design choice, not science.
RIM_SMOOTHING = 1.0
# Rounds of the rim-width / print-scale fixed point (core.rim.plan_rim);
# it converges to 0.1 % in two or three. Numerical, not science.
RIM_PLAN_ROUNDS = 6
# A Census subdivision whose symmetric difference with the area is below
# this fraction of the area's size is the area itself (a picked town), not
# a neighbour. Loose on purpose: a boundary saved with rounded coordinates
# must still match. Numerical, not science.
RIM_SAME_AREA_TOLERANCE = 0.01

# Percentile of the in-polygon DEM samples used as a lake's plane elevation.
# COP30 is radar-derived and noisy/void over open water; a low percentile
# rejects shoreline and noise highs. Source: user spec 2026-09-03.
WATER_LEVEL_PERCENTILE = 10

# OSM tag selections for water features. Source: user spec 2026-09-03
# (brook added with F-28 W-4; note it is rare in OSM tagging).
WATER_POLYGON_VALUES = ("lake", "reservoir", "pond")  # natural=water + water=…
# natural=water with no water=* subtag also counts (F-55, 2026-12-11 brief:
# Easton Pond, Newport, is tagged that way, as are 21 of Newport's water
# bodies), and so does the older reservoir tagging, landuse=…
RESERVOIR_LANDUSE_VALUES = ("reservoir",)
WATERWAY_VALUES = ("river", "stream", "brook")  # waterway=…

# --- Parks / green space (F-45, F-72; D-10) -------------------------------

# OSM tags that count as green space for the parks part: parks, nature
# reserves and protected areas, golf courses, recreation grounds, village
# greens, cemeteries, grass and meadow. Andrew's call, 2026-12-20 (D-10):
# green means parks and protected open space. `boundary=*` features are
# `type=boundary` relations as often as multipolygons (the Cape Cod National
# Seashore is one), so core.osm fetches both kinds.
GREEN_SPACE_TAGS = {
    "leisure": ("park", "garden", "nature_reserve", "golf_course"),
    "landuse": ("grass", "meadow", "recreation_ground", "village_green", "cemetery"),
    "boundary": ("protected_area", "national_park"),
}

# Woods, behind the Parks layer's Woods checkbox, off by default (Andrew
# 2026-12-20): OSM maps woods in scattered traced pieces, so on Cape Cod
# they painted hundreds of patches wherever someone had traced trees while
# the real open space printed in pieces.
WOODS_TAGS = {
    "landuse": ("forest",),
    "natural": ("wood",),
}

# A protected area counts when its `protect_class` protects nature (OSM's
# classes 1 to 7: strict reserves, national parks, natural monuments,
# habitat management, protected landscapes, sustainable use, nature
# features) or says nothing, which most do. Classes 11 to 19 protect a
# resource (a water supply, fishing, hunting, soil), 21 to 29 a social or
# political interest (community, culture, military, historic) and 97 to 99
# something else: regulatory zones that can cover a whole town, not open
# land. In the Cape Cod rectangle this leaves out two well sites and one
# town field (F-72, 2026-12-20).
PROTECT_CLASS_NATURE_MAX = 7

# Green-space recess into the terrain, print mm; the parks part fills it
# flush. PROPOSED (D-10): two layers at 0.2 mm.
PARK_RECESS_MM = 0.4

# --- Small-feature cleanup (F-73) -----------------------------------------

# Green patches and inland water bodies too small to print well go back to
# terrain before the parts are built (core.cleanup). The thresholds are
# print millimetres, so they hold for any place and print size (Andrew
# 2026-12-20). The UI's Auto values come from the rule below, mirrored in
# `frontend/src/lib/settings.js` (autoCleanup); a request carries numbers,
# and 0 turns a filter off. The backend's own defaults are the floors.
#
# Area minimums: a patch or pond must print at least CLEANUP_PATCH_LINES
# extrusion lines across (two walls and one line between them), at least
# CLEANUP_MIN_CELLS grid cells (a 2 x 2 block; smaller shapes are noise at
# that grid), and at least this fraction of the print's area, so a map of a
# large extent drops the same share of its small features whatever its
# print size. The fractions reproduce the 4 mm2 and 2 mm2 Andrew agreed for
# the Cape Cod slab (about 205 x 235 mm, 2026-12-20); ponds keep the lower
# minimum because kettle ponds are the Cape's character.
CLEANUP_PATCH_LINES = 3
CLEANUP_MIN_CELLS = 4
CLEANUP_PATCH_AREA_FRACTION = 1 / 12000
CLEANUP_POND_AREA_FRACTION = 1 / 24000
CLEANUP_AREA_FLOOR_MM2 = (CLEANUP_PATCH_LINES * EXTRUSION_LINE_WIDTH_MM) ** 2

# A piece narrower than the strip width is dropped only when it is also
# under the area minimum: long thin features (barrier beaches, spits, river
# corridors) stay, short slivers and ragged edges go. The width is what the
# printer can make: the narrowest road the app prints, never under one
# extrusion line or one grid cell (Andrew 2026-12-20, via hq).
CLEANUP_STRIP_MM = min(ROAD_WIDTHS_MM.values())

# Gaps between green patches narrower than this are filled: a strip of
# terrain between two patches narrower than two walls can't print cleanly
# either, and filling erases nothing (Andrew 2026-12-20: about 1 mm).
CLEANUP_GAP_LINES = 2
CLEANUP_GAP_MM = CLEANUP_GAP_LINES * EXTRUSION_LINE_WIDTH_MM

# --- Buildings (F-46, PROPOSED D-9) --------------------------------------

# Height per storey when only `building:levels` is tagged. The brief's
# "about 3 m".
BUILDING_LEVEL_HEIGHT_M = 3.0

# Height when neither `height` nor `building:levels` is tagged: a two-storey
# house. PROPOSED.
BUILDING_DEFAULT_HEIGHT_M = 6.0

# Buildings whose footprint prints smaller than this are dropped: roughly a
# 1 mm square, two extrusion lines each way. PROPOSED.
BUILDING_MIN_FOOTPRINT_MM2 = 1.0

# --- Parts (F-45, PROPOSED D-7/D-8) --------------------------------------

# A feature part (water, roads, parks) fills the recess carved for it, flush
# with the surrounding surface, and reaches this far below the carved
# terrain so that its edges never thin to zero and the slicer sees no gap.
# Half a 0.2 mm layer. PROPOSED.
PART_EMBED_MM = 0.1

# When a grid cell touches more than one feature, the part it joins, highest
# priority first. A road across a lake prints as road (a causeway); a pond in
# a park prints as water. PROPOSED.
PART_PRIORITY = ("roads", "water", "parks")

# --- Mesh / print guards -------------------------------------------------

# Maximum vertical exaggeration accepted; higher values are clamped.
# Source: original app author default.
Z_EXAG_MAX = 20.0

# If computed relief exceeds this, treat it as a unit/CRS error and fail loudly
# rather than emit a broken mesh. Metres. Source: original app author default.
RELIEF_SANITY_MAX_M = 20000.0

# --- DEM datasets --------------------------------------------------------

# Default DEM product when none is specified: USGS 3DEP 1/3 arc-second read
# straight from the public AWS tiles, no key (D-11, PROPOSED 2026-12-01;
# was OpenTopography's COP30).
DEFAULT_DATASET = "USGS10m_aws"

# Dataset id -> provider id. The `_aws` products are read directly from
# public cloud-optimized GeoTIFF tiles (no API key, see DIRECT_DEM_SOURCES);
# the rest go through OpenTopography: USGS products via /API/usgsdem
# (datasetName=...), global ones via /API/globaldem (demtype=...).
DATASET_ALIASES = {
    "USGS10m_aws": "USGS10m_aws",
    "USGS30m_aws": "USGS30m_aws",
    "COP30_aws": "COP30_aws",
    "USGS10m": "USGS10m",
    "USGS30m": "USGS30m",
    "SRTMGL1": "SRTMGL1",
    "COP30": "COP30",
    "COP90": "COP90",
    "NASADEM": "NASADEM",
    "AW3D30": "AW3D30",
}

# Datasets that must use the USGS DEM endpoint rather than the global one.
USGSDEM_DATASETS = {"USGS10m", "USGS30m"}

# Keyless sources: 1° x 1° COG tiles on public S3 buckets, read by window.
# `usgs` tiles are named by their north-west corner (n42w072 spans 41–42 N,
# 72–71 W); `copernicus` tiles by their south-west corner (N41_00_W072_00).
# Verified live 2026-12-01 (both answer HTTP 200 for the Newport tile).
DIRECT_DEM_SOURCES = {
    "USGS10m_aws": {
        "naming": "usgs",
        "url": "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{tile}/USGS_13_{tile}.tif",
    },
    "USGS30m_aws": {
        "naming": "usgs",
        "url": "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/{tile}/USGS_1_{tile}.tif",
    },
    "COP30_aws": {
        "naming": "copernicus",
        "url": "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{tile}_DEM/Copernicus_DSM_COG_10_{tile}_DEM.tif",
    },
}

# Nominal cell size per dataset, metres: drives the UI's resolution readout
# and auto-resolution only; the backend always measures the real raster.
DATASET_RESOLUTION_M = {
    "USGS10m_aws": 10,
    "USGS30m_aws": 30,
    "COP30_aws": 30,
    "USGS10m": 10,
    "USGS30m": 30,
    "SRTMGL1": 30,
    "COP30": 30,
    "COP90": 90,
    "NASADEM": 30,
    "AW3D30": 30,
}

# Margin added around the area's bounding box when requesting the DEM,
# degrees (~100 m), so reprojection has data past the edge to sample.
DEM_FETCH_MARGIN_DEG = 0.001

# --- Overpass (OSM features) ---------------------------------------------

# Public Overpass endpoints, tried in order with retries (see core.osm).
# overpass.nchc.org.tw removed 2026-09-03 (F-24): its DNS no longer resolves.
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# Identifying User-Agent per OSM usage policy. overpass-api.de rejects the
# default python-requests agent with HTTP 406 (verified 2026-09-03, F-24).
# Contact email left out of the public repo (D-6, Andrew 2026-12-14).
OVERPASS_USER_AGENT = "TopoMaps/2.0 (personal terrain-print app)"

# Server-side query timeout and the HTTP read timeout wrapping it, seconds.
OVERPASS_QUERY_TIMEOUT_S = 90
OVERPASS_HTTP_TIMEOUT_S = 100

# --- Cache ---------------------------------------------------------------

# Downloaded DEMs are static: cached without expiry, keyed by dataset and
# bounds. Overpass results expire after a week so edits in OSM show up and
# the public servers aren't hit for every repeat of the same area.
OSM_CACHE_TTL_S = 7 * 24 * 3600

# --- Attribution (shown in the app and written into exports) ------------

ATTRIBUTION_OSM = "Features © OpenStreetMap contributors (ODbL)"
ATTRIBUTION_DEM = {
    "USGS10m_aws": "Elevation: USGS 3DEP 1/3 arc-second (public domain)",
    "USGS30m_aws": "Elevation: USGS 3DEP 1 arc-second (public domain)",
    "COP30_aws": "Elevation: Copernicus DEM GLO-30 © ESA / Airbus (Copernicus licence)",
    "USGS10m": "Elevation: USGS 3DEP 1/3 arc-second via OpenTopography",
    "USGS30m": "Elevation: USGS 3DEP 1 arc-second via OpenTopography",
    "SRTMGL1": "Elevation: NASA SRTM GL1 via OpenTopography",
    "COP30": "Elevation: Copernicus DEM GLO-30 © ESA via OpenTopography",
    "COP90": "Elevation: Copernicus DEM GLO-90 © ESA via OpenTopography",
    "NASADEM": "Elevation: NASADEM via OpenTopography",
    "AW3D30": "Elevation: JAXA ALOS World 3D 30 m via OpenTopography",
}
