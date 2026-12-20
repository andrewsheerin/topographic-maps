"""Drawn rectangles (F-62) and the ocean inside them (F-63).

A lat/lon rectangle is turned on the UTM grid by the meridian convergence, so
the old inscribed-rectangle clip printed less than was drawn. Now the drawn
shape is squared through the midpoints of its sides, the grid is that
rectangle, every cell of it prints (straight edges, the long side exact,
F-37), and the ocean inside either fills to the edges or is cut away, with a
rim along the coast as an option."""

import geopandas as gpd
import numpy as np
import pytest
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from core import rectangle
from core.dem import Grid, inside_area, prepare_grid
from core.features import build_feature_grid
from core.model import build_model
from core.osm import OsmFeatures
from core.pipeline import clip_and_scale
from core.solids import LAND, WATER, cell_ok_mask, largest_true_rect

# --- Detection and squaring ---------------------------------------------------


def test_detects_drawn_rectangles_only():
    assert rectangle.is_latlon_rectangle(box(-70.7, 41.5, -69.9, 42.1))
    # Leaflet's ring: closed, corners in draw order.
    ring = [(-71.33, 41.47), (-71.29, 41.47), (-71.29, 41.51), (-71.33, 41.51)]
    assert rectangle.is_latlon_rectangle(Polygon(ring + ring[:1]))
    turned = Polygon([(0, 0), (1, 0.1), (0.9, 1), (-0.1, 0.9)])
    triangle = Polygon([(0, 0), (1, 0), (1, 1)])
    two_parts = box(0, 0, 1, 1).union(box(2, 2, 3, 3))
    holed = Polygon(
        box(0, 0, 1, 1).exterior.coords, [box(0.2, 0.2, 0.4, 0.4).exterior.coords]
    )
    for geom in (turned, triangle, two_parts, holed):
        assert not rectangle.is_latlon_rectangle(geom)


def test_squared_rectangle_runs_through_the_midpoints_of_the_drawn_sides():
    # Around Cape Cod: UTM zone 19, about 0.8 degrees of convergence.
    drawn = box(-70.70, 41.50, -69.92, 42.10)
    r = rectangle.squared(drawn)
    assert r.epsg == 32619
    to_utm = Transformer.from_crs(4326, 32619, always_xy=True)
    minx, miny, maxx, maxy = r.box_utm.bounds
    assert to_utm.transform(-70.70, 41.80)[0] == pytest.approx(minx)
    assert to_utm.transform(-69.92, 41.80)[0] == pytest.approx(maxx)
    assert to_utm.transform(-70.31, 41.50)[1] == pytest.approx(miny)
    assert to_utm.transform(-70.31, 42.10)[1] == pytest.approx(maxy)
    drawn_utm = gpd.GeoSeries([drawn], crs=4326).to_crs(32619).iloc[0]
    # Same ground area to 0.1 %, and the corners trade slivers: the drawn
    # corners sit hundreds of metres off the squared ones.
    assert r.box_utm.area == pytest.approx(drawn_utm.area, rel=1e-3)
    assert drawn_utm.symmetric_difference(r.box_utm).area < 0.03 * r.box_utm.area
    corner_off = max(
        Point(c).distance(r.box_utm.exterior) for c in drawn_utm.exterior.coords
    )
    assert 200 < corner_off < 1000
    # The WGS84 polygon is exactly the UTM rectangle once reprojected.
    back = gpd.GeoSeries([r.polygon_wgs84], crs=4326).to_crs(32619).iloc[0]
    assert back.symmetric_difference(r.box_utm).area < 1.0
    assert not rectangle.is_latlon_rectangle(r.polygon_wgs84)


# --- The grid: a drawn rectangle prints at its drawn extent ----------------------


def _slope_tiff() -> bytes:
    """1 arc-second WGS84 raster near Newport rising to the north-east."""
    n = 300
    rows, cols = np.mgrid[0:n, 0:n].astype(np.float32)
    data = 20.0 + (n - 1 - rows) * (80.0 / (n - 1)) + cols * (10.0 / (n - 1))
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=n,
            width=n,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(-71.40, 41.55, 1 / 3600, 1 / 3600),
            nodata=-9999.0,
        ) as dst:
            dst.write(data, 1)
        return mem.read()


DRAWN = box(-71.38, 41.48, -71.34, 41.53)  # taller than wide, 1.5 degrees turned


def test_rectangle_prints_at_its_drawn_extent_with_straight_edges():
    tiff = _slope_tiff()
    rect = rectangle.squared(DRAWN)
    grid = prepare_grid(rect.polygon_wgs84, tiff)
    present = rectangle.present_cells(grid.poly_utm, grid.dem.shape, grid.transform)
    dem, transform, scale_xy = clip_and_scale(
        grid.dem, grid.transform, grid.px_m, 120.0, False, None, None, present
    )
    H, W = dem.shape
    px = grid.px_m
    minx, miny, maxx, maxy = rect.box_utm.bounds
    # Every vertex is in the rectangle and has data: a full grid, no stair
    # steps, spanning the rectangle to within a cell per side.
    assert np.isfinite(dem).all()
    assert inside_area(rect.box_utm, dem.shape, transform).all()
    assert (W - 1) * px == pytest.approx(maxx - minx, abs=2 * px)
    assert (H - 1) * px == pytest.approx(maxy - miny, abs=2 * px)
    assert 0 <= (transform.c + px / 2) - minx < px
    assert 0 <= maxy - (transform.f - px / 2) < px
    # The old clip on the turned footprint would have printed less.
    turned = prepare_grid(DRAWN, tiff)
    r0, r1, c0, c1 = largest_true_rect(cell_ok_mask(turned.dem))
    assert (r1 - r0 + 1) * (c1 - c0 + 1) < 0.97 * (H - 1) * (W - 1)

    grid = Grid(dem, transform, px, grid.epsg, grid.poly_utm)
    cell_ok = cell_ok_mask(dem)
    fg = build_feature_grid(
        grid, OsmFeatures(), scale_xy, 1.0, None, None, None, None, cell_ok
    )
    model = build_model(
        grid,
        fg,
        scale_xy=scale_xy,
        z_scale=1.0,
        base_mm=2.0,
        buildings=None,
        dataset="USGS10m",
        settings={},
    )
    # Exact long side (F-37), the aspect of the drawn rectangle, and straight
    # edges: the terrain's vertices fill the grid's rows and columns.
    sx, sy, _ = model.size_mm
    assert sy == pytest.approx(120.0)
    assert sy / sx == pytest.approx((maxy - miny) / (maxx - minx), rel=0.02)
    tv = model.parts[0].mesh.vertices
    assert np.unique(np.round(tv[:, 0], 6)).size == W
    assert np.unique(np.round(tv[:, 1], 6)).size == H
    assert len(tv) == 2 * H * W


# --- Ocean inside the rectangle: Fill and Cut away --------------------------------

PX = 10.0
TRANSFORM = from_origin(0.0, 200.0, PX, PX)  # 20 x 20 vertices
EPSG = 32619
SEA_M = 0.5
SCALE_XY = 0.0001  # 1 mm per 10 m: one cell is 1 mm


def _coastal_dem():
    """Land at 10 m west of column 14, ocean (below sea level) from column
    14 east, no data in the open ocean's far corner, and an enclosed pond at
    sea level in the land."""
    dem = np.full((20, 20), 10.0, dtype=np.float32)
    dem[:, 14:] = -1.0
    dem[0:4, 17:] = np.nan
    dem[5:8, 3:6] = 0.0
    return dem


def _water_layer():
    return {
        "sea": True,
        "lakes": False,
        "streams": False,
        "sea_level_m": SEA_M,
        "recess_mm": 0.6,
    }


def _features(dem):
    grid = Grid(dem, TRANSFORM, PX, EPSG, box(0, 0, 200, 200))
    cell_ok = cell_ok_mask(dem)
    return build_feature_grid(
        grid, OsmFeatures(), SCALE_XY, 1.0, _water_layer(), None, None, None, cell_ok
    )


def test_fill_makes_every_ocean_cell_water_out_to_the_edge():
    out = rectangle.apply_ocean(_coastal_dem(), TRANSFORM, "fill", SEA_M)
    assert np.isfinite(out).all()
    assert np.all(out[:, 14:] == np.float32(SEA_M))  # ocean and nodata alike
    assert np.all(out[5:8, 3:6] == np.float32(SEA_M))
    assert np.all(out[:, :14][np.isfinite(out[:, :14]) & (out[:, :14] > 1)] == 10.0)
    fg = _features(out)
    assert fg.cell_ok.all()  # a solid slab
    # Cells with any corner in the sea join the water part (D-8): the last
    # land column of cells is 12.
    assert np.all(fg.cell_class[:, 13:] == WATER)
    assert np.all(fg.cell_class[:, :13][~_pond_cells()] == LAND)
    assert np.all(fg.z_flat[:, 14:] == np.float32(SEA_M))
    assert np.all(fg.z_carved[:, 14:] < SEA_M)  # recessed under the water part


def _pond_cells():
    m = np.zeros((19, 19), dtype=bool)
    m[4:8, 2:6] = True  # the pond's vertices and the any-corner halo
    return m[:, :13]


def test_cut_away_drops_the_ocean_and_keeps_enclosed_water():
    dem = _coastal_dem()
    out = rectangle.apply_ocean(dem, TRANSFORM, "cut", SEA_M)
    assert out.shape == dem.shape  # the grid, and so the scale, is unchanged
    assert np.isnan(out[:, 14:]).all()  # the ocean that reaches the edge
    assert np.all(out[5:8, 3:6] == np.float32(SEA_M))  # the pond stays
    assert np.all(out[:, :14][np.isfinite(dem[:, :14]) & (dem[:, :14] > 1)] == 10.0)
    fg = _features(out)
    assert not fg.cell_ok[:, 13:].any()  # nothing printed over the ocean
    assert fg.cell_ok[:, :13].all()
    assert not (fg.cell_class[:, 13:] == WATER).any()
    assert np.all(fg.cell_class[4:8, 2:6] == WATER)  # the pond prints as water


def test_cut_away_rim_hugs_the_coast_inside_the_rectangle():
    dem = _coastal_dem()
    rim_m = 22.0  # about two cells: vertices 5 m and 15 m off the land's edge
    out = rectangle.apply_ocean(dem, TRANSFORM, "cut", SEA_M, rim_m=rim_m)
    assert out.shape == dem.shape  # the rim adds nothing outside the rectangle
    assert np.all(out[:, 14:16] == np.float32(SEA_M))  # the rim, at sea level
    assert np.isnan(out[:, 17:]).all()  # open ocean beyond it stays cut
    assert np.all(out[5:8, 3:6] == np.float32(SEA_M))
    fg = _features(out)
    assert np.all(fg.cell_class[:, 13:15] == WATER)
    assert fg.cell_ok[:, :15].all()
    assert not fg.cell_ok[:, 16:].any()
    assert np.all(fg.z_carved[:, 14:16] < SEA_M)  # recessed, filled by the part


def test_ocean_mode_rejects_unknown_values():
    with pytest.raises(ValueError, match="fill"):
        rectangle.apply_ocean(_coastal_dem(), TRANSFORM, "keep", SEA_M)
