"""End-to-end generation: area -> DEM + OSM (fetched in parallel) -> grid ->
features -> named solids -> Model.

Each step's CRS is explicit: the DEM and OSM features arrive in WGS84, are
reprojected to the area's UTM zone, and every metric operation (buffering,
clipping, carving) happens there. Print scale is computed from the extent the
mesh actually spans (F-37), after the optional clean-edge clip (F-35/F-36). A
drawn rectangle is squared on the UTM grid first and prints at its drawn
extent (F-62, core.rectangle)."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rasterio.transform import Affine

import constants
from core import dem as dem_mod
from core import features as features_mod
from core import model as model_mod
from core import osm as osm_mod
from core import rectangle, solids
from core import rim as rim_mod
from core.geometry import polygon_from_geojson
from models.schemas import GenerateRequest

METERS_TO_MM = constants.METERS_TO_MM


def _scale_xy_from_extent(
    dem: np.ndarray, transform: Affine, target_max_mm: float
) -> float:
    """Print scale (mm-per-metre / METERS_TO_MM) from the extent the mesh
    actually spans: vertices sit at pixel centres, so a grid of n pixels
    covers n-1 cell intervals (F-37)."""
    width_m = max(dem.shape[1] - 1, 1) * abs(transform.a)
    height_m = max(dem.shape[0] - 1, 1) * abs(transform.e)
    max_dim_m = max(width_m, height_m)
    if max_dim_m <= 0 or not np.isfinite(max_dim_m):
        raise RuntimeError(
            "Clipped DEM has invalid extent; try reducing downsample or adjusting the area."
        )
    return float(target_max_mm) / (max_dim_m * METERS_TO_MM)


def trim_to_cells(
    dem: np.ndarray, transform: Affine, present: np.ndarray | None = None
):
    """Cut the grid down to the bounding box of the cells that will mesh,
    so the print scale is computed from exactly the footprint that prints
    (F-37 for cropped areas: the working grid carries a margin of empty
    cells around the area). `present` names the cells that count (default:
    the cells with data; a drawn rectangle passes its whole footprint, F-62).
    Returns (dem, transform)."""
    cell_ok = solids.cell_ok_mask(dem) if present is None else present
    rows = np.nonzero(cell_ok.any(axis=1))[0]
    cols = np.nonzero(cell_ok.any(axis=0))[0]
    if rows.size == 0:
        raise RuntimeError(
            "No complete grid cells inside the area — the area is too small for "
            "this DEM resolution; reduce downsample or pick a larger area."
        )
    r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    return dem[r0 : r1 + 2, c0 : c1 + 2], transform * Affine.translation(c0, r0)


def _clip_clean_rect(
    dem: np.ndarray,
    transform: Affine,
    aspect_wh: float | None = None,
    present: np.ndarray | None = None,
):
    """Clip the DEM to the largest axis-aligned rectangle fully inside its
    footprint (F-35), optionally of a given width:height ratio centred on
    the drawn area (F-36). Returns (dem, transform)."""
    cell_ok = solids.cell_ok_mask(dem) if present is None else present
    if aspect_wh is None:
        r0, r1, c0, c1 = solids.largest_true_rect(cell_ok)
    else:
        r0, r1, c0, c1 = solids.largest_true_rect_with_aspect(cell_ok, aspect_wh)
    dem2 = dem[r0 : r1 + 2, c0 : c1 + 2]
    return dem2, transform * Affine.translation(c0, r0)


def clip_and_scale(
    dem: np.ndarray,
    transform: Affine,
    px_m: float,
    target_max_mm: float,
    clean_edges: bool,
    clip_width_mm: float | None,
    clip_height_mm: float | None,
    present: np.ndarray | None = None,
):
    """Shared clip + scale resolution (F-35/F-36). With clip dimensions the
    typed millimetres govern the scale (Target max size is ignored — user
    call 2026-09-04); the terrain is never stretched, so a custom W:H lands
    within one cell of the requested ratio and a square is exact. `present`
    is the cell footprint to clip within (default: the cells with data).
    Returns (dem, transform, scale_xy)."""
    dims = clip_width_mm is not None or clip_height_mm is not None
    if dims and not (clean_edges and clip_width_mm and clip_height_mm):
        raise RuntimeError(
            "Clip dimensions need 'Straight edges' on and BOTH width and "
            "height (equal values make a square)."
        )
    if clean_edges:
        aspect = float(clip_width_mm) / float(clip_height_mm) if dims else None
        dem, transform = _clip_clean_rect(dem, transform, aspect, present)
    else:
        dem, transform = trim_to_cells(dem, transform, present)
    if dims:
        n_cols_cells = dem.shape[1] - 1
        scale_xy = float(clip_width_mm) / (n_cols_cells * px_m * METERS_TO_MM)
    else:
        scale_xy = _scale_xy_from_extent(dem, transform, target_max_mm)
    return dem, transform, scale_xy


def _rim_target_mm(req: GenerateRequest) -> float:
    """The long side the rim is sized against. With clip dimensions the
    clip governs the scale, so the larger of the two stands in for it (the
    rim is then approximate: the clip is cut from inside the footprint)."""
    s = req.sizing
    if s.clean_edges and s.clip_width_mm and s.clip_height_mm:
        return max(s.clip_width_mm, s.clip_height_mm)
    return s.target_max_mm


def _layer(enabled_model) -> dict | None:
    """A layer's request model as a plain dict, or None when it is off."""
    if enabled_model is None or not enabled_model.enabled:
        return None
    return enabled_model.model_dump()


def generate(req: GenerateRequest, progress=None) -> model_mod.Model:
    """Run the whole pipeline for one request. `progress(step, fraction,
    detail)` is called as work proceeds (the UI's progress bar)."""
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    def report(step: str, frac: float, detail: str = "") -> None:
        if progress:
            progress(step, frac, detail)

    polygon = polygon_from_geojson(req.area)
    # A drawn rectangle becomes a rectangle on the UTM grid and prints at
    # exactly that extent (F-62); the ocean inside it fills or is cut away
    # (F-63) once the sea is on.
    rect = (
        rectangle.squared(polygon) if rectangle.is_latlon_rectangle(polygon) else None
    )
    if rect is not None:
        polygon = rect.polygon_wgs84
    layers = req.layers
    water = _layer(layers.water)
    roads = _layer(layers.roads)
    parks = _layer(layers.parks)
    buildings = _layer(layers.buildings)
    ocean = water["ocean"] if rect is not None and water and water["sea"] else None
    want = osm_mod.OsmRequest(
        road_classes=tuple(roads["classes"]) if roads else (),
        lakes=bool(water and water["lakes"]),
        streams=bool(water and water["streams"]),
        named_streams_only=bool(water and water["named_only"]),
        buildings=bool(buildings),
        parks=bool(parks),
        woods=bool(parks and parks["woods"]),
    )

    # The ocean rim widens the footprint, so it is planned before the DEM
    # is fetched; OSM features stay inside the area. A drawn rectangle keeps
    # its edges: its rim, if any, goes inside it (Cut away, below).
    rim = None
    footprint = polygon
    if rect is None and water and water["rim"] and water["rim_mm"] > 0:
        rim = rim_mod.plan_for_area(polygon, water["rim_mm"], _rim_target_mm(req))
        if rim.band_utm.is_empty:
            rim = None  # no coastal edge: an inland area
        else:
            footprint = rim.footprint_wgs84(polygon)

    # Network first, both at once: the DEM and the OSM features are
    # independent downloads, so the wall time is the slower of the two.
    report("fetch", 0.02, "Downloading elevation and OpenStreetMap features")
    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_dem = pool.submit(dem_mod.fetch_dem, req.dem_dataset, footprint.bounds)
        f_osm = pool.submit(osm_mod.fetch_osm, polygon, want)
        dem_bytes = f_dem.result()
        timings["fetch_dem_s"] = round(time.perf_counter() - t, 3)
        report("fetch", 0.15, "Elevation ready; waiting for OpenStreetMap")
        osm = f_osm.result()
    timings["fetch_s"] = round(time.perf_counter() - t, 3)

    report("raster", 0.3, "Reprojecting and sampling the terrain")
    t = time.perf_counter()
    grid = dem_mod.prepare_grid(
        polygon,
        dem_bytes,
        req.resolution.downsample,
        req.resolution.upsample,
        extra_utm=rim.band_utm if rim else None,
    )
    if rim:
        grid.dem = rim_mod.apply_rim(
            grid.dem, grid.transform, grid.poly_utm, rim, water["sea_level_m"]
        )
    # A rectangle's footprint is the whole rectangle, data or not, so the
    # clip and the scale come from what was drawn.
    present = None
    if rect is not None:
        present = rectangle.present_cells(grid.poly_utm, grid.dem.shape, grid.transform)
    dem, transform, scale_xy = clip_and_scale(
        grid.dem,
        grid.transform,
        grid.px_m,
        req.sizing.target_max_mm,
        req.sizing.clean_edges,
        req.sizing.clip_width_mm,
        req.sizing.clip_height_mm,
        present,
    )
    if ocean:
        rim_m = 0.0
        if ocean == "cut" and water["rim"]:
            rim_m = water["rim_mm"] / (scale_xy * METERS_TO_MM)
        dem = rectangle.apply_ocean(dem, transform, ocean, water["sea_level_m"], rim_m)
    grid = dem_mod.Grid(dem, transform, grid.px_m, grid.epsg, grid.poly_utm)
    cell_ok = solids.cell_ok_mask(grid.dem)
    timings["raster_s"] = round(time.perf_counter() - t, 3)

    report("features", 0.45, "Placing water, roads, parks and buildings")
    t = time.perf_counter()
    fg = features_mod.build_feature_grid(
        grid,
        osm,
        scale_xy,
        req.sizing.z_scale,
        water,
        roads,
        parks,
        buildings,
        cell_ok,
        cleanup=layers.cleanup.model_dump(),
    )
    timings["features_s"] = round(time.perf_counter() - t, 3)

    report("mesh", 0.6, "Building the parts")
    t = time.perf_counter()
    model = model_mod.build_model(
        grid,
        fg,
        scale_xy=scale_xy,
        z_scale=req.sizing.z_scale,
        base_mm=req.sizing.base_thickness_mm,
        buildings=buildings,
        dataset=dem_mod.normalize_dataset(req.dem_dataset),
        settings=req.model_dump(exclude={"area"}),
        progress=lambda s, f, d: report("mesh", 0.6 + 0.35 * f, d),
    )
    timings["mesh_s"] = round(time.perf_counter() - t, 3)
    timings["total_s"] = round(time.perf_counter() - t_all, 3)
    model.timings = timings
    report("done", 1.0, "Model ready")
    return model
