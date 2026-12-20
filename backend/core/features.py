"""Features on the grid: water, roads, parks and buildings, as masks and
carve depths over the working DEM.

Two surfaces come out of this, both in metres on the vertex grid:
  z_flat   the DEM with the sea and each lake flattened to its plane — the
           surface the feature parts fill up to;
  z_carved z_flat minus the deepest recess any feature asks for at that
           vertex (deepest wins everywhere, D-2) — the terrain's top.
Print millimetres convert to metres of elevation through the print scale and
the vertical exaggeration: delta_m = mm / (scale_xy * z_scale * METERS_TO_MM).
Masks are per vertex; the parts are assigned per cell in `assign_cells`.
Green patches and inland water bodies too small to print well are cleaned
up on the cell grid first (F-73, core.cleanup) and go back to terrain."""

import math
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
from rasterio import features as rfeatures
from rasterio.transform import Affine
from shapely.geometry.base import BaseGeometry

import constants
from core.cleanup import cells_touching, clean_mask, vertices_inside
from core.dem import Grid
from core.osm import Building, OsmFeatures
from core.rim import rim_vertices
from core.solids import (
    LAND,
    PARKS,
    ROADS,
    WATER,
    erode_id_pinches,
    resolve_part_pinches,
)

METERS_TO_MM = constants.METERS_TO_MM


@dataclass
class BuildingStats:
    height_m: float
    height_source: str
    ground_mean_m: float
    ground_min_m: float
    cells: int


@dataclass
class FeatureGrid:
    z_flat: np.ndarray
    z_carved: np.ndarray
    cell_ok: np.ndarray
    cell_class: np.ndarray  # (H-1, W-1) int8: LAND / PARKS / WATER / ROADS
    building_cells: np.ndarray  # (H-1, W-1) int32: index into `buildings`, -1 none
    buildings: list[BuildingStats] = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def finite_nonneg(v, *, cap: float) -> float:
    """Coerce to a finite value in [0, cap]; non-numeric/negative/NaN -> 0."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(v) or v < 0:
        return 0.0
    return min(v, cap)


def mm_to_m(mm: float, scale_xy: float, z_scale: float) -> float:
    """Print millimetres of depth -> metres of elevation at this print's
    horizontal scale and vertical exaggeration."""
    return mm / (scale_xy * z_scale * METERS_TO_MM)


def feature_width_floor_mm(px_m: float, scale_xy: float) -> float:
    """The narrowest renderable feature width, print mm (F-28 W-5): one DEM
    cell at print scale, or one extrusion line, whichever is larger."""
    cell_mm = px_m * scale_xy * METERS_TO_MM
    return max(cell_mm, constants.EXTRUSION_LINE_WIDTH_MM)


@dataclass
class CleanupCells:
    """The small-feature thresholds (F-73) for one print, in grid cells:
    areas as cell counts, widths as whole cells (k = ceil(mm / cell_mm), so
    a piece of k - 1 cells is narrower than the width and one of k cells is
    at least it). All zero: no cleanup."""

    patch_cells: float = 0.0
    pond_cells: float = 0.0
    strip_k: int = 0
    gap_k: int = 0
    # Named features stay at or above this (F-76); 0 = no exception.
    floor_cells: float = 0.0


def cleanup_in_cells(
    cleanup: dict | None, px_m: float, scale_xy: float
) -> CleanupCells:
    """The request's cleanup values (print mm, 0 = off) in cells of this grid.
    The floor for named features is the printability floor itself: three
    extrusion lines square, never under a 2 x 2 block of cells."""
    if not cleanup:
        return CleanupCells()
    cell_mm = px_m * scale_xy * METERS_TO_MM

    def area_cells(mm2) -> float:
        return finite_nonneg(mm2, cap=1e9) / cell_mm**2

    def width_cells(mm) -> int:
        mm = finite_nonneg(mm, cap=constants.CARVE_WIDTH_CAP_MM)
        return math.ceil(mm / cell_mm - 1e-9) if mm > 0 else 0

    floor = 0.0
    if cleanup.get("keep_named", True):
        floor = max(
            constants.CLEANUP_AREA_FLOOR_MM2 / cell_mm**2, constants.CLEANUP_MIN_CELLS
        )
    return CleanupCells(
        patch_cells=area_cells(cleanup.get("min_patch_mm2")),
        pond_cells=area_cells(cleanup.get("min_pond_mm2")),
        strip_k=width_cells(cleanup.get("min_strip_mm")),
        gap_k=width_cells(cleanup.get("fill_gap_mm")),
        floor_cells=floor,
    )


def named_flags(geoms: list, names: list) -> list[bool]:
    """Which of `geoms` carry a name: `names` runs parallel to the geometry
    list and may be shorter (the rest are unnamed)."""
    return [bool(names[i]) if i < len(names) else False for i in range(len(geoms))]


# --- Reprojection helpers -----------------------------------------------------


def areas_to_utm(geoms_wgs84: list, epsg: int, poly_utm: BaseGeometry) -> gpd.GeoSeries:
    """WGS84 areal geometries -> the grid's UTM CRS, clipped to the area."""
    if not geoms_wgs84:
        return gpd.GeoSeries([], crs=epsg)
    gs = gpd.GeoSeries(geoms_wgs84, crs="EPSG:4326").to_crs(epsg)
    gs = gs.intersection(poly_utm)
    return gs[~gs.is_empty & gs.is_valid]


def lines_to_utm(
    records: list[tuple[str, BaseGeometry]], epsg: int, poly_utm: BaseGeometry
) -> gpd.GeoDataFrame:
    """(class, LineString) tuples -> UTM GeoDataFrame with a `cls` column,
    clipped to the area."""
    if not records:
        return gpd.GeoDataFrame({"cls": []}, geometry=[], crs=epsg)
    gdf = gpd.GeoDataFrame(
        {"cls": [c for c, _ in records]},
        geometry=[g for _, g in records],
        crs="EPSG:4326",
    ).to_crs(epsg)
    gdf["geometry"] = gdf.geometry.intersection(poly_utm)
    return gdf[~gdf.is_empty & gdf.geometry.is_valid]


# --- Rasterization ------------------------------------------------------------


def _vertex_mask(geoms, shape, transform, all_touched=True) -> np.ndarray:
    shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros(shape, dtype=bool)
    return (
        rfeatures.rasterize(
            shapes,
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype=np.uint8,
            all_touched=all_touched,
        )
        == 1
    )


def _fractional_coverage(geoms_buffered, shape, transform, aa: int) -> np.ndarray:
    """Area fraction of each cell covered by the buffers (F-28 W-2): rasterize
    on an `aa`-times finer grid (cell-centre test, unbiased), then
    block-average back down to [0, 1] per cell."""
    shapes = [(g, 1) for g in geoms_buffered if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros(shape, dtype=np.float32)
    h, w = shape
    fine = rfeatures.rasterize(
        shapes,
        out_shape=(h * aa, w * aa),
        transform=transform * Affine.scale(1.0 / aa),
        fill=0,
        dtype=np.uint8,
    )
    return fine.reshape(h, aa, w, aa).mean(axis=(1, 3), dtype=np.float32)


# --- Water -----------------------------------------------------------------------


def flatten_sea(dem: np.ndarray, sea_level_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Every finite cell at or below sea level becomes one plane at sea level
    (F-33). Returns (z_flat, sea_mask). Known limitation: below-sea-level
    inland basins also match."""
    sea = np.isfinite(dem) & (dem <= float(sea_level_m))
    out = dem.copy()
    out[sea] = np.float32(sea_level_m)
    return out, sea


def flatten_lakes(
    dem: np.ndarray,
    transform: Affine,
    lake_polys,
    min_cells: float = 0.0,
    strip_k: int = 0,
    cell_ok: np.ndarray | None = None,
    floor_cells: float = 0.0,
    named: list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Each lake polygon becomes its own plane at the WATER_LEVEL_PERCENTILE
    of the DEM inside it (F-22): COP30 is noisy over open water, and lakes at
    different elevations must not share a level. Then the cleanup (F-73) on
    the cells the lakes would print: pieces under `min_cells`, and pieces
    narrower than `strip_k` cells that are also under `min_cells`, go back
    to the terrain; a piece a named lake (`named`, parallel to `lake_polys`)
    touches stays at or above `floor_cells` (F-76). Returns (z_flat,
    lake_mask, counts) with the number of water bodies kept and dropped."""
    out = dem.copy()
    lake_id = np.full(dem.shape, -1, dtype=np.int32)
    for i, geom in enumerate(lake_polys):
        if geom is None or geom.is_empty:
            continue
        mask = _vertex_mask([geom], dem.shape, transform) & np.isfinite(dem)
        if not mask.any():
            continue
        plane_m = float(np.percentile(dem[mask], constants.WATER_LEVEL_PERCENTILE))
        out[mask] = np.float32(plane_m)
        lake_id[mask] = i
    lake_mask = lake_id >= 0
    n_bodies = len(np.unique(lake_id[lake_mask]))
    if lake_mask.any() and (min_cells > 0 or strip_k > 1):
        cells = cells_touching(lake_mask)
        if cell_ok is not None:
            cells &= cell_ok
        named_cells = None
        if named and any(named):
            ids = [i for i, flag in enumerate(named) if flag]
            named_cells = cells_touching(np.isin(lake_id, ids))
        cells, _ = clean_mask(cells, min_cells, strip_k, 0, floor_cells, named_cells)
        keep = lake_mask & vertices_inside(cells)
        dropped = lake_mask & ~keep
        out[dropped] = dem[dropped]
        lake_mask = keep
    n_kept = len(np.unique(lake_id[lake_mask]))
    return out, lake_mask, {"ponds_kept": n_kept, "ponds_dropped": n_bodies - n_kept}


def stream_depth_field(
    dem: np.ndarray,
    transform: Affine,
    gdf_streams: gpd.GeoDataFrame,
    scale_xy: float,
    z_scale: float,
    widths_mm: dict,
    depth_mm: float,
    protect_mask: np.ndarray | None,
    aa: int = constants.STREAM_AA_FACTOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve depth (metres) for waterway centrelines (F-22/F-28): per class
    width, a V-profile of STREAM_PROFILE rings combined per cell by maximum,
    each ring scaled by its fractional cell coverage (anti-aliased), widths
    clamped up to the renderable floor. Protected cells (sea, lakes) get
    none. Returns (depth_m, stream_mask) where the mask is cells with >= 50%
    coverage — the ones the water part paints."""
    depth = np.zeros(dem.shape, dtype=np.float32)
    coverage_total = np.zeros(dem.shape, dtype=np.float32)
    depth_mm = finite_nonneg(depth_mm, cap=constants.CARVE_DEPTH_CAP_MM)
    if depth_mm <= 0 or len(gdf_streams) == 0:
        return depth, np.zeros(dem.shape, dtype=bool)

    px_m = abs(transform.a)
    floor_mm = feature_width_floor_mm(px_m, scale_xy)
    delta_full = mm_to_m(depth_mm, scale_xy, z_scale)

    for wclass in constants.STREAM_WIDTHS_MM:
        subset = gdf_streams[gdf_streams["cls"] == wclass]
        if subset.empty:
            continue
        width_mm = finite_nonneg(
            (widths_mm or {}).get(wclass, constants.STREAM_WIDTHS_MM[wclass]),
            cap=constants.CARVE_WIDTH_CAP_MM,
        )
        if width_mm <= 0:
            continue
        width_mm = max(width_mm, floor_mm)
        for width_frac, depth_frac in sorted(
            constants.STREAM_PROFILE, key=lambda p: p[1]
        ):
            half_m = (width_mm * width_frac / 2) / (scale_xy * METERS_TO_MM)
            coverage = _fractional_coverage(
                subset.geometry.buffer(half_m), dem.shape, transform, aa
            )
            np.maximum(depth, np.float32(delta_full * depth_frac) * coverage, out=depth)
            if width_frac == 1.0:
                np.maximum(coverage_total, coverage, out=coverage_total)

    apply = np.isfinite(dem) & (depth > 0)
    if protect_mask is not None:
        apply &= ~protect_mask
    depth[~apply] = 0.0
    return depth, (coverage_total >= 0.5) & apply


# --- Roads ------------------------------------------------------------------------


def road_depth_field(
    dem: np.ndarray,
    transform: Affine,
    gdf_roads: gpd.GeoDataFrame,
    scale_xy: float,
    z_scale: float,
    etch: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve depth (metres) for road centrelines: per class a hard-edged
    buffer of the print width (clamped up to the renderable floor, D-1) and
    depth; where classes overlap the deepest wins (D-2). Returns
    (depth_m, road_mask)."""
    depth = np.zeros(dem.shape, dtype=np.float32)
    if len(gdf_roads) == 0:
        return depth, np.zeros(dem.shape, dtype=bool)
    px_m = abs(transform.a)
    floor_mm = feature_width_floor_mm(px_m, scale_xy)
    for level in constants.ROAD_WIDTHS_MM:
        cfg = (etch or {}).get(level) or {}
        width_mm = finite_nonneg(
            cfg.get("width_mm", constants.ROAD_WIDTHS_MM[level]),
            cap=constants.CARVE_WIDTH_CAP_MM,
        )
        depth_mm = finite_nonneg(
            cfg.get("depth_mm", constants.ROAD_DEPTH_MM),
            cap=constants.CARVE_DEPTH_CAP_MM,
        )
        if width_mm <= 0 or depth_mm <= 0:
            continue
        subset = gdf_roads[gdf_roads["cls"] == level]
        if subset.empty:
            continue
        width_mm = max(width_mm, floor_mm)
        half_m = (width_mm / 2) / (scale_xy * METERS_TO_MM)
        mask = _vertex_mask(list(subset.geometry.buffer(half_m)), dem.shape, transform)
        delta = np.float32(mm_to_m(depth_mm, scale_xy, z_scale))
        np.maximum(depth, mask * delta, out=depth)
    apply = np.isfinite(dem) & (depth > 0)
    depth[~apply] = 0.0
    return depth, apply


# --- Buildings ------------------------------------------------------------------


def rasterize_buildings(
    buildings: list[Building],
    grid: Grid,
    cell_ok: np.ndarray,
    z_flat: np.ndarray,
    scale_xy: float,
    min_footprint_mm2: float,
) -> tuple[np.ndarray, list[BuildingStats]]:
    """Building footprints -> per-cell building index on the (H-1, W-1) cell
    grid (a cell belongs to the building whose footprint contains its
    centre), with per-building ground statistics from the four corners of
    its cells. Buildings printing smaller than `min_footprint_mm2`, or
    rasterizing to no cell, are dropped. Same-building corner pinches are
    eroded so each building is a manifold body."""
    H1, W1 = cell_ok.shape
    none = np.full((H1, W1), -1, dtype=np.int32)
    if not buildings:
        return none, []

    gs = areas_to_utm([b.geometry for b in buildings], grid.epsg, grid.poly_utm)
    cell_mm2 = (grid.px_m * scale_xy * METERS_TO_MM) ** 2
    min_area_m2 = float(min_footprint_mm2) / (scale_xy * METERS_TO_MM) ** 2
    keep = gs[gs.area >= min_area_m2]
    if keep.empty:
        return none, []
    idx = keep.index.to_numpy()
    # Cell (i, j) is centred half a pixel south-east of vertex (i, j).
    cell_transform = grid.transform * Affine.translation(0.5, 0.5)
    raster = rfeatures.rasterize(
        [(geom, int(k) + 1) for k, geom in zip(idx, keep.geometry)],
        out_shape=(H1, W1),
        transform=cell_transform,
        fill=0,
        dtype=np.int32,
        all_touched=False,
    )
    cells = raster.astype(np.int32) - 1
    cells[~cell_ok] = -1
    cells = erode_id_pinches(cells)

    counts = np.bincount(cells[cells >= 0], minlength=len(buildings))
    too_small = counts * cell_mm2 < float(min_footprint_mm2)
    cells[(cells >= 0) & too_small[np.maximum(cells, 0)]] = -1
    counts = np.bincount(cells[cells >= 0], minlength=len(buildings))

    # Ground under each building: mean and min over its cells' four corners.
    ci, cj = np.nonzero(cells >= 0)
    ids = cells[ci, cj]
    corner_z = np.stack(
        [
            z_flat[ci, cj],
            z_flat[ci, cj + 1],
            z_flat[ci + 1, cj],
            z_flat[ci + 1, cj + 1],
        ],
        axis=1,
    ).astype(np.float64)
    sums = np.bincount(ids, weights=corner_z.sum(axis=1), minlength=len(buildings))
    mins = np.full(len(buildings), np.inf)
    np.minimum.at(mins, ids, corner_z.min(axis=1))

    # Compact to the surviving buildings, renumbering cells 0..k-1.
    survivors = np.nonzero(counts > 0)[0]
    remap = np.full(len(buildings), -1, dtype=np.int32)
    remap[survivors] = np.arange(len(survivors), dtype=np.int32)
    out_cells = np.where(cells >= 0, remap[np.maximum(cells, 0)], -1).astype(np.int32)
    stats = [
        BuildingStats(
            height_m=buildings[k].height_m,
            height_source=buildings[k].height_source,
            ground_mean_m=float(sums[k] / (4 * counts[k])),
            ground_min_m=float(mins[k]),
            cells=int(counts[k]),
        )
        for k in survivors
    ]
    return out_cells, stats


# --- Putting the layers together -------------------------------------------------


def assign_cells(cell_ok: np.ndarray, vmasks: dict[str, np.ndarray]) -> np.ndarray:
    """Vertex masks -> one class per cell. A cell joins a feature when any
    of its four corners is in that feature's mask, the highest-priority
    feature winning (constants.PART_PRIORITY, D-8); then every feature class
    is made pinch-free so each part is a manifold solid."""
    H1, W1 = cell_ok.shape
    cls = np.full((H1, W1), LAND, dtype=np.int8)
    order = {"parks": PARKS, "water": WATER, "roads": ROADS}
    for key in reversed(constants.PART_PRIORITY):  # lowest priority first
        m = vmasks.get(key)
        if m is None or not m.any():
            continue
        cls[cells_touching(m) & cell_ok] = order[key]
    cls[~cell_ok] = LAND
    return resolve_part_pinches(cls, cell_ok)


def build_feature_grid(
    grid: Grid,
    osm: OsmFeatures,
    scale_xy: float,
    z_scale: float,
    water: dict | None,
    roads: dict | None,
    parks: dict | None,
    buildings: dict | None,
    cell_ok: np.ndarray,
    cleanup: dict | None = None,
) -> FeatureGrid:
    """All layers on the grid. Each `water`/`roads`/`parks`/`buildings`
    argument is the resolved request dict for that layer, or None when the
    layer is off; `cleanup` is the small-feature thresholds in print mm
    (F-73), or None for no cleanup."""
    dem = grid.dem
    H, W = dem.shape
    z_flat = dem.copy()
    depth = np.zeros((H, W), dtype=np.float32)
    vmasks: dict[str, np.ndarray] = {}
    counts: dict = {}
    cc = cleanup_in_cells(cleanup, grid.px_m, scale_xy)

    water_mask = np.zeros((H, W), dtype=bool)
    if water:
        recess_m = mm_to_m(
            finite_nonneg(water.get("recess_mm"), cap=constants.CARVE_DEPTH_CAP_MM),
            scale_xy,
            z_scale,
        )
        # The ocean rim (F-53) is already flat at sea level; it is water
        # whether or not the sea inside the area is.
        protect = rim_vertices(dem, grid.poly_utm, grid.transform)
        if water.get("sea"):
            z_flat, sea = flatten_sea(z_flat, water.get("sea_level_m"))
            protect |= sea
        if water.get("lakes"):
            lakes_utm = areas_to_utm(osm.lakes, grid.epsg, grid.poly_utm)
            lake_named = named_flags(osm.lakes, osm.lake_names)
            z_flat, lake_mask, lake_counts = flatten_lakes(
                z_flat,
                grid.transform,
                list(lakes_utm),
                cc.pond_cells,
                cc.strip_k,
                cell_ok,
                cc.floor_cells,
                [lake_named[i] for i in lakes_utm.index],
            )
            protect |= lake_mask
            counts["lakes"] = int(len(lakes_utm))
            counts.update(lake_counts)
        depth[protect] = np.float32(recess_m)
        water_mask |= protect
        if water.get("streams"):
            streams_utm = lines_to_utm(osm.streams, grid.epsg, grid.poly_utm)
            d, stream_mask = stream_depth_field(
                z_flat,
                grid.transform,
                streams_utm,
                scale_xy,
                z_scale,
                water.get("stream_widths_mm"),
                water.get("stream_depth_mm"),
                protect,
            )
            np.maximum(depth, d, out=depth)
            water_mask |= stream_mask
            counts["streams"] = int(len(streams_utm))
        vmasks["water"] = water_mask

    if roads:
        roads_utm = lines_to_utm(osm.roads, grid.epsg, grid.poly_utm)
        d, road_mask = road_depth_field(
            z_flat, grid.transform, roads_utm, scale_xy, z_scale, roads.get("etch")
        )
        np.maximum(depth, d, out=depth)
        vmasks["roads"] = road_mask
        counts["roads"] = int(len(roads_utm))

    if parks:
        parks_utm = areas_to_utm(osm.parks, grid.epsg, grid.poly_utm)
        inside = (
            _vertex_mask(list(parks_utm), (H, W), grid.transform, all_touched=False)
            & np.isfinite(z_flat)
            & ~water_mask
        )
        # The cleanup works on the cells that would print (F-73); the carve
        # then covers the vertices inside the kept cells, which the
        # any-corner rule turns back into exactly those cells. A piece any
        # named park touches stays at the printability floor (F-76).
        named_cells = None
        park_named = named_flags(osm.parks, osm.park_names)
        named_utm = [g for i, g in zip(parks_utm.index, parks_utm) if park_named[i]]
        if named_utm and cc.floor_cells > 0:
            named_cells = cells_touching(
                _vertex_mask(named_utm, (H, W), grid.transform, all_touched=False)
            )
        park_cells, park_counts = clean_mask(
            cells_touching(inside) & cell_ok,
            cc.patch_cells,
            cc.strip_k,
            cc.gap_k,
            cc.floor_cells,
            named_cells,
        )
        park_mask = vertices_inside(park_cells) & np.isfinite(z_flat) & ~water_mask
        recess_m = mm_to_m(
            finite_nonneg(parks.get("recess_mm"), cap=constants.CARVE_DEPTH_CAP_MM),
            scale_xy,
            z_scale,
        )
        np.maximum(depth, park_mask * np.float32(recess_m), out=depth)
        vmasks["parks"] = park_mask
        counts["parks"] = int(len(parks_utm))
        counts["green_patches"] = park_counts["pieces"]
        counts["green_patches_kept"] = park_counts["pieces_kept"]

    depth[~np.isfinite(z_flat)] = 0.0
    z_carved = z_flat - depth
    cell_class = assign_cells(cell_ok, vmasks)

    building_cells = np.full(cell_ok.shape, -1, dtype=np.int32)
    building_stats: list[BuildingStats] = []
    if buildings:
        # Ground statistics come from the carved terrain, so a building over
        # a road trench still reaches down to the surface it stands on.
        building_cells, building_stats = rasterize_buildings(
            osm.buildings,
            grid,
            cell_ok,
            z_carved,
            scale_xy,
            buildings.get("min_footprint_mm2"),
        )
        counts["buildings_fetched"] = len(osm.buildings)
        counts["buildings"] = len(building_stats)

    return FeatureGrid(
        z_flat=z_flat,
        z_carved=z_carved,
        cell_ok=cell_ok,
        cell_class=cell_class,
        building_cells=building_cells,
        buildings=building_stats,
        counts=counts,
    )
