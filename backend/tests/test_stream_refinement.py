"""Tests for the F-28 stream-rendering refinement, at the scale from the
motivating case: ~9.5 km box printed at 250 mm on COP30 (30 m cells), i.e.
scale_xy ≈ 2.63e-5 and one DEM cell ≈ 0.79 mm at print scale."""

import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString

import constants
from core.features import feature_width_floor_mm, stream_depth_field
from tests.test_water import stream_gdf

PX_M = 30.0
SCALE_XY = 250.0 / (9500.0 * 1000.0)
Z_SCALE = 1.0
DELTA_FULL_M = 0.4 / (SCALE_XY * Z_SCALE * 1000.0)


def _flat_dem(n=40, value=1000.0):
    dem = np.full((n, n), value, dtype=np.float32)
    transform = from_origin(0.0, n * PX_M, PX_M, PX_M)
    return dem, transform


def test_fractional_coverage_produces_intermediate_depths():
    dem, transform = _flat_dem()
    streams = stream_gdf([("brook", LineString([(0.0, 0.0), (1200.0, 1200.0)]))])
    depth, _ = stream_depth_field(
        dem, transform, streams, SCALE_XY, Z_SCALE, {"brook": 0.6}, 0.4, None
    )
    carved = depth[depth > 0]
    assert carved.size > 0
    intermediate = carved[
        (carved > 0.01 * DELTA_FULL_M) & (carved < 0.95 * DELTA_FULL_M)
    ]
    assert intermediate.size > 0
    assert carved.max() <= DELTA_FULL_M * 1.0001


def test_v_profile_is_monotonically_deeper_toward_centerline():
    dem, transform = _flat_dem()
    y_center = 600.0
    streams = stream_gdf([("river", LineString([(0.0, y_center), (1200.0, y_center)]))])
    depth, _ = stream_depth_field(
        dem, transform, streams, SCALE_XY, Z_SCALE, {"river": 4.7}, 0.4, None
    )
    depth_by_row = depth.mean(axis=1)
    center_row = int(np.argmax(depth_by_row))
    rows = np.where(depth_by_row > 0)[0]
    assert rows.size >= 5
    for r in rows:
        if r < center_row:
            assert depth_by_row[r] <= depth_by_row[r + 1] + 1e-6
        if r > center_row:
            assert depth_by_row[r] <= depth_by_row[r - 1] + 1e-6
    assert depth_by_row[center_row] >= 0.9 * DELTA_FULL_M


def test_width_floor_clamps_sub_floor_requests():
    assert feature_width_floor_mm(30.0, SCALE_XY) == 30.0 * SCALE_XY * 1000.0
    assert feature_width_floor_mm(10.0, SCALE_XY) == constants.EXTRUSION_LINE_WIDTH_MM

    dem, transform = _flat_dem()
    line = LineString([(0.0, 605.0), (1200.0, 605.0)])
    floor_mm = feature_width_floor_mm(PX_M, SCALE_XY)
    below, _ = stream_depth_field(
        dem,
        transform,
        stream_gdf([("stream", line)]),
        SCALE_XY,
        Z_SCALE,
        {"stream": 0.1},
        0.4,
        None,
    )
    at_floor, _ = stream_depth_field(
        dem,
        transform,
        stream_gdf([("stream", line)]),
        SCALE_XY,
        Z_SCALE,
        {"stream": floor_mm},
        0.4,
        None,
    )
    assert np.allclose(below, at_floor)
    assert (below > 0).any()
