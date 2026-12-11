"""Ocean rim (F-53): the band goes on coastal edges only, stops cleanly at a
land border, is sized in print mm with the rim counted in the print's long
side, and joins the water part flat at sea level. Synthetic geometry in a
UTM zone (metres); no network and no Census file."""

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from core import places, rim
from core.dem import Grid
from core.features import build_feature_grid
from core.osm import OsmFeatures
from core.pipeline import clip_and_scale
from core.solids import WATER, cell_ok_mask

EPSG = 32619
AREA = box(0, 0, 1000, 1000)  # the town, metres
NEIGHBOUR = box(1000, 0, 2000, 1000)  # shares the town's east edge
SEA_M = 0.5


def test_band_runs_along_the_coast_and_stops_at_the_land_border():
    r = 50.0
    band = rim.coastal_band(AREA, r, NEIGHBOUR)
    # The west, north and south edges are coast: the band is there, r wide.
    assert band.contains(Point(-0.9 * r, 500))
    assert not band.contains(Point(-1.1 * r, 500))
    assert band.contains(Point(500, 1000 + 0.9 * r))
    assert band.contains(Point(500, -0.9 * r))
    # Nothing on the land border, and the band ends a full rim width short
    # of the neighbour (polygonal buffers sit a hair inside the true circle).
    assert band.distance(NEIGHBOUR) >= 0.99 * r
    assert not band.contains(Point(990, 1000 + 0.5 * r))
    assert not band.intersects(AREA.buffer(-1e-6))


def test_band_with_no_land_around_rings_the_area():
    band = rim.coastal_band(AREA, 50.0, None)
    for pt in [(-25, 500), (1025, 500), (500, -25), (500, 1025)]:
        assert band.contains(Point(pt))


def test_inland_area_gets_no_band():
    land = box(-5000, -5000, 6000, 6000).difference(AREA)
    assert rim.coastal_band(AREA, 50.0, land).is_empty


def test_smoothing_fills_a_cove_narrower_than_the_rim():
    # A 20 m notch cut into the coast fills with rim instead of tracing it.
    notched = AREA.difference(box(490, 900, 510, 1000.1))
    band = rim.coastal_band(notched, 50.0, None)
    assert band.contains(Point(500, 950))


def test_rim_width_counts_in_the_long_side():
    # A 1000 m square at 100 mm with a 2 mm rim on every side: the long side
    # spans 1000 m + 2r, so r = 2 mm x (1000 + 2r) / 100 mm -> r = 20.833 m.
    plan = rim.plan_rim(AREA, 2.0, 100.0, None, EPSG, by_elevation=False)
    assert plan.width_m == pytest.approx(1000 / 48, rel=1e-3)


def _grid_with_rim(by_elevation, land_m=10.0, ocean_m=-1.0):
    """A 10 m grid around AREA: land inside, `ocean_m` outside, then the rim
    planned for 100 mm and applied as the pipeline does."""
    px = 10.0
    transform = from_origin(-200, 1200, px, px)
    n = 141
    xs = -200 + px * np.arange(n)
    ys = 1200 - px * np.arange(n)
    X, Y = np.meshgrid(xs, ys)
    dem = np.where((X >= 0) & (X <= 1000) & (Y >= 0) & (Y <= 1000), land_m, ocean_m)
    dem = dem.astype(np.float32)
    land = None if by_elevation else NEIGHBOUR
    plan = rim.plan_rim(AREA, 2.0, 100.0, land, EPSG, by_elevation)
    # What prepare_grid hands over: elevations kept in the area and band.
    keep = rim.inside_area(AREA.union(plan.band_utm), dem.shape, transform)
    dem[~keep] = np.nan
    return rim.apply_rim(dem, transform, AREA, plan, SEA_M), transform, plan


def test_rim_on_the_grid_is_sea_level_and_the_print_is_exact():
    dem, transform, plan = _grid_with_rim(by_elevation=False)
    rim_v = rim.rim_vertices(dem, AREA, transform)
    assert rim_v.any()
    assert np.all(dem[rim_v] == np.float32(SEA_M))
    # Long side exact (F-37) with the rim in it.
    dem2, t2, scale_xy = clip_and_scale(dem, transform, 10.0, 100.0, False, None, None)
    cells = cell_ok_mask(dem2)
    rows = np.nonzero(cells.any(axis=1))[0]
    cols = np.nonzero(cells.any(axis=0))[0]
    cell_mm = 10.0 * scale_xy * 1000.0
    long_mm = max(rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1) * cell_mm
    assert long_mm == pytest.approx(100.0, abs=1e-9)
    # The rim on the west edge prints 2 mm wide, to within one cell.
    mid = dem2.shape[0] // 2
    west = rim.rim_vertices(dem2, AREA, t2)[mid]
    first_land = np.nonzero(~west & np.isfinite(dem2[mid]))[0][0]
    rim_mm = (first_land - np.nonzero(west)[0][0]) * cell_mm
    assert abs(rim_mm - 2.0) <= cell_mm
    # And none on the land border to the east.
    assert not west[first_land:].any()


def test_rim_joins_the_water_part_even_with_sea_off():
    dem, transform, _ = _grid_with_rim(by_elevation=False)
    grid = Grid(dem, transform, 10.0, EPSG, AREA)
    cell_ok = cell_ok_mask(dem)
    water = {"sea": False, "lakes": False, "streams": False, "recess_mm": 0.6}
    fg = build_feature_grid(
        grid, OsmFeatures(), 0.0001, 1.0, water, None, None, None, cell_ok
    )
    rim_v = rim.rim_vertices(dem, AREA, transform)
    rim_cells = rim_v[:-1, :-1] & rim_v[:-1, 1:] & rim_v[1:, :-1] & rim_v[1:, 1:]
    assert np.all(fg.cell_class[rim_cells & cell_ok] == WATER)
    assert np.all(fg.z_flat[rim_v] == np.float32(SEA_M))
    assert np.all(fg.z_carved[rim_v] < SEA_M)  # recessed under the water part


def test_elevation_fallback_keeps_only_low_or_missing_ground():
    # Without Census land the DEM decides: ground above sea level outside
    # the area is land (no rim), at/below sea level or no data is ocean.
    dem, transform, _ = _grid_with_rim(by_elevation=True, ocean_m=-1.0)
    assert rim.rim_vertices(dem, transform=transform, poly_utm=AREA).any()
    high, transform, _ = _grid_with_rim(by_elevation=True, ocean_m=5.0)
    assert not rim.rim_vertices(high, AREA, transform).any()
    nodata, transform, _ = _grid_with_rim(by_elevation=True, ocean_m=np.nan)
    assert rim.rim_vertices(nodata, AREA, transform).any()


def test_census_neighbours_exclude_the_area_itself(monkeypatch):
    # A picked town comes back from the Census file too; it must not count
    # as its own neighbour (that would cut the rim off everywhere).
    to_wgs = lambda g: gpd.GeoSeries([g], crs=EPSG).to_crs(4326).iloc[0]  # noqa: E731
    monkeypatch.setattr(
        places, "subdivisions_near", lambda geom: [to_wgs(AREA), to_wgs(NEIGHBOUR)]
    )
    land = rim.other_land_utm(AREA, AREA.buffer(200), EPSG)
    assert land.area == pytest.approx(NEIGHBOUR.area, rel=1e-3)
    monkeypatch.setattr(places, "subdivisions_near", lambda geom: [])
    assert rim.other_land_utm(AREA, AREA.buffer(200), EPSG) is None
