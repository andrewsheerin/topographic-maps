"""Ocean rim (F-53): a band of sea a few print millimetres wide around the
area's coastal edges, flat at sea level, printed as part of the Water part.

Which edges are coastal. The band is the area grown by the rim width, minus
the land around it, grown by the same width so the rim stops cleanly where
the area meets land:
  census     the neighbouring Census county subdivisions. The cartographic
             boundary files are cut at the shoreline, so a town's outline is
             its coast everywhere except its land borders.
  elevation  where the Census file has nothing around the area (outside the
             US, or the file missing): band vertices at or below sea level,
             or with no data (open ocean), are coastal; the rest are land.
The outer edge is smoothed by a morphological closing (grow by r + s,
shrink by s; constants.RIM_SMOOTHING) so it doesn't trace every pier.

The rim widens the footprint, so its width in ground metres depends on the
print scale, which depends on the footprint: `plan_rim` iterates the two to
a fixed point on the vector extent. The final scale still comes from the
cells that mesh (F-37), so the long side is exact and the rim lands within
a fraction of a cell of its width in mm. All geometry is in the area's UTM
CRS (metres)."""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

import constants
from core import places
from core.dem import inside_area
from core.geometry import utm_epsg_from_lon_lat

METERS_TO_MM = constants.METERS_TO_MM


@dataclass
class RimPlan:
    band_utm: BaseGeometry  # where the rim may go (outside the area)
    epsg: int
    width_m: float
    by_elevation: bool  # True: keep only band vertices at/below sea level or nodata

    def footprint_wgs84(self, area_wgs84: BaseGeometry) -> BaseGeometry:
        """The area plus the band, in WGS84: what the DEM has to cover."""
        band = gpd.GeoSeries([self.band_utm], crs=self.epsg).to_crs(4326).iloc[0]
        return area_wgs84.union(band)


def _polygons(geom: BaseGeometry) -> list[BaseGeometry]:
    if geom.is_empty:
        return []
    return list(geom.geoms) if hasattr(geom, "geoms") else [geom]


def coastal_band(
    area_utm: BaseGeometry, width_m: float, land_utm: BaseGeometry | None
) -> BaseGeometry:
    """The rim band for a rim `width_m` wide: the area grown and smoothed,
    minus the area, minus the other land grown by the same width. Pieces
    that no longer touch the area (cut off by a neighbour) are dropped."""
    s = constants.RIM_SMOOTHING * width_m
    outer = area_utm.buffer(width_m + s).buffer(-s)
    band = outer.difference(area_utm)
    if land_utm is not None and not land_utm.is_empty:
        band = band.difference(land_utm.buffer(width_m))
    near = area_utm.buffer(width_m * 1e-3)
    return unary_union([p for p in _polygons(band) if p.intersects(near)])


def _extent_m(geom: BaseGeometry) -> float:
    w, s, e, n = geom.bounds
    return max(e - w, n - s)


def plan_rim(
    area_utm: BaseGeometry,
    width_mm: float,
    target_max_mm: float,
    land_utm: BaseGeometry | None,
    epsg: int,
    by_elevation: bool,
) -> RimPlan:
    """The band for a rim `width_mm` wide on a print whose long side is
    `target_max_mm`, the long side including the rim. Converges in a few
    rounds: each round changes the extent by at most 2 x the rim, a small
    fraction of the print."""
    width_m = width_mm * _extent_m(area_utm) / target_max_mm
    band = coastal_band(area_utm, width_m, land_utm)
    for _ in range(constants.RIM_PLAN_ROUNDS):
        extent_m = _extent_m(area_utm.union(band))
        new_width_m = width_mm * extent_m / target_max_mm
        if abs(new_width_m - width_m) < 1e-3 * width_m:
            break
        width_m = new_width_m
        band = coastal_band(area_utm, width_m, land_utm)
    return RimPlan(band, epsg, float(width_m), by_elevation)


def other_land_utm(area_utm: BaseGeometry, search_utm: BaseGeometry, epsg: int):
    """Census land around the area, in UTM, excluding the area itself: the
    union of every county subdivision within `search_utm`, minus the area.
    None when the Census file has nothing there (or is missing), which sends
    the rim to the elevation test."""
    search_wgs84 = gpd.GeoSeries([search_utm], crs=epsg).to_crs(4326).iloc[0]
    try:
        cands = places.subdivisions_near(search_wgs84)
    except FileNotFoundError:
        return None
    if not cands:
        return None
    utm = gpd.GeoSeries(cands, crs=4326).to_crs(epsg).buffer(0.0)
    # A town picked from the list comes back as one of these; it is the
    # area, not a neighbour. Matched loosely so rounded coordinates match.
    tol = constants.RIM_SAME_AREA_TOLERANCE * area_utm.area
    others = [g for g in utm if g.symmetric_difference(area_utm).area > tol]
    if not others:
        return unary_union([])  # Census covers it and nothing borders it
    return unary_union(others).difference(area_utm)


def plan_for_area(
    area_wgs84: BaseGeometry, width_mm: float, target_max_mm: float
) -> RimPlan:
    """The rim plan for an area in WGS84: its UTM zone, the Census land
    around it (or the elevation fallback), and the band."""
    lon, lat = area_wgs84.centroid.coords[0]
    epsg = utm_epsg_from_lon_lat(lon, lat)
    area_utm = gpd.GeoSeries([area_wgs84], crs=4326).to_crs(epsg).iloc[0].buffer(0.0)
    # Land matters out to the band's reach (rim + smoothing) plus one more
    # rim width; the final width is a few percent above this first guess.
    first_m = width_mm * _extent_m(area_utm) / target_max_mm
    reach_m = (3.0 + constants.RIM_SMOOTHING) * first_m
    land = other_land_utm(area_utm, area_utm.buffer(reach_m), epsg)
    return plan_rim(area_utm, width_mm, target_max_mm, land, epsg, land is None)


def rim_vertices(dem: np.ndarray, poly_utm: BaseGeometry, transform) -> np.ndarray:
    """The rim on a working grid: every finite vertex outside the area.
    The grid is NaN outside the area except where `apply_rim` set the rim."""
    return np.isfinite(dem) & ~inside_area(poly_utm, dem.shape, transform)


def apply_rim(
    dem: np.ndarray,
    transform,
    poly_utm: BaseGeometry,
    plan: RimPlan,
    sea_level_m: float,
) -> np.ndarray:
    """Set the rim on a grid that holds real elevations inside the area and
    its band: band vertices become sea level (the water surface), or, in
    the elevation fallback, only those at/below sea level or without data
    do and the rest become NaN. Returns the new grid."""
    out = dem.copy()
    outside = ~inside_area(poly_utm, dem.shape, transform)
    rim = outside & inside_area(plan.band_utm, dem.shape, transform)
    if plan.by_elevation:
        rim &= ~(dem > float(sea_level_m))  # NaN (no data) counts as ocean
    out[outside] = np.nan
    out[rim] = np.float32(sea_level_m)
    return out
