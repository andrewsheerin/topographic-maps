"""Water on the grid (F-22/F-28/F-33) and Overpass geometry parsing. No
network calls.

The contract under test: each lake is flattened to ITS OWN plane (10th
percentile of the DEM inside its polygon); the recess comes separately as a
depth, delta = mm / (scale_xy * z_scale * METERS_TO_MM); streams carve
everywhere except inside a flattened lake or the sea."""

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from core.features import (
    flatten_lakes,
    flatten_sea,
    mm_to_m,
    stream_depth_field,
)
from core.osm import _relation_polygon, _way_polygon


def stream_gdf(records, epsg=32611):
    """(class, LineString) tuples -> the GeoDataFrame the carve expects."""
    return gpd.GeoDataFrame(
        {"cls": [c for c, _ in records]}, geometry=[g for _, g in records], crs=epsg
    )


PX_M = 10.0
SCALE_XY = 0.001  # mm per metre / METERS_TO_MM
Z_SCALE = 2.0
TRANSFORM = from_origin(0.0, 200.0, PX_M, PX_M)  # 20x20 pixels of 10 m

# Pixel windows rows/cols 2..6 and 12..16, inset 1 unit so all_touched
# rasterization doesn't bleed into neighbouring pixels.
LAKE1_BOX = box(21.0, 131.0, 69.0, 179.0)  # rows 2:7, cols 2:7
LAKE2_BOX = box(121.0, 31.0, 169.0, 79.0)  # rows 12:17, cols 12:17


def _dem_with_two_lakes():
    rng = np.random.default_rng(7)
    dem = np.full((20, 20), 100.0, dtype=np.float32)
    dem[2:7, 2:7] = 150.0 + rng.uniform(-5.0, 5.0, (5, 5))
    dem[12:17, 12:17] = 300.0 + rng.uniform(-5.0, 5.0, (5, 5))
    return dem


def test_mm_to_m_conversion():
    # 0.6 mm at scale 0.001 (1 mm per m) with 2x exaggeration = 0.3 m
    assert mm_to_m(0.6, SCALE_XY, Z_SCALE) == 0.3


def test_each_lake_flattens_to_its_own_plane():
    dem = _dem_with_two_lakes()
    z_flat, mask, counts = flatten_lakes(dem, TRANSFORM, [LAKE1_BOX, LAKE2_BOX])
    assert counts == {"ponds_kept": 2, "ponds_dropped": 0}
    lake1, lake2 = z_flat[2:7, 2:7], z_flat[12:17, 12:17]
    assert np.all(lake1 == lake1[0, 0]) and np.all(lake2 == lake2[0, 0])
    assert lake1[0, 0] == np.float32(np.percentile(dem[2:7, 2:7], 10))
    assert lake2[0, 0] == np.float32(np.percentile(dem[12:17, 12:17], 10))
    assert lake1[0, 0] != lake2[0, 0]  # no global water elevation
    assert mask[2:7, 2:7].all() and mask[12:17, 12:17].all()
    assert mask.sum() == 50
    assert np.all(z_flat[~mask] == dem[~mask])


def test_stream_carves_outside_but_not_through_a_lake():
    dem = _dem_with_two_lakes()
    z_flat, lake_mask, _ = flatten_lakes(dem, TRANSFORM, [LAKE1_BOX])
    streams = stream_gdf([("stream", LineString([(0.0, 155.0), (200.0, 155.0)]))])
    depth, color_mask = stream_depth_field(
        z_flat, TRANSFORM, streams, SCALE_XY, Z_SCALE, {"stream": 1.0}, 0.4, lake_mask
    )
    assert np.all(depth[4, :2] > 0)  # carved before the lake
    assert np.all(depth[4, 7:] > 0)  # carved after the lake
    assert np.all(depth[4, 2:7] == 0)  # lake plane untouched
    assert np.all(depth[:3, :] == 0)  # rows away from the stream untouched
    assert color_mask[4, :2].all() and color_mask[4, 7:].all()
    assert not color_mask[4, 2:7].any()
    # Full depth at the centreline: 0.4 mm -> 0.2 m here.
    assert depth.max() <= np.float32(mm_to_m(0.4, SCALE_XY, Z_SCALE)) * 1.0001


def test_sea_flattens_to_plane_and_protects_from_streams():
    rng = np.random.default_rng(21)
    dem = np.full((20, 20), 50.0, dtype=np.float32)
    dem[:, :8] = rng.uniform(-0.4, 0.4, (20, 8))  # the bay
    dem[0, 0] = np.nan
    z_flat, sea = flatten_sea(dem, 0.5)
    assert sea[1:, :8].all() and not sea[:, 8:].any()
    assert not sea[0, 0]  # NaN is never sea
    assert np.all(z_flat[sea] == np.float32(0.5))
    assert np.all(z_flat[:, 8:] == 50.0)
    assert np.isnan(z_flat[0, 0])
    depth, _ = stream_depth_field(
        z_flat,
        TRANSFORM,
        stream_gdf([("stream", LineString([(0.0, 155.0), (200.0, 155.0)]))]),
        SCALE_XY,
        Z_SCALE,
        {"stream": 1.0},
        0.4,
        sea,
    )
    assert np.all(depth[4, :8] == 0)  # bay intact
    assert np.all(depth[4, 8:] > 0)  # land carved


def test_way_polygon_parses_closed_ways_only():
    closed = {
        "type": "way",
        "geometry": [
            {"lon": 0.0, "lat": 0.0},
            {"lon": 1.0, "lat": 0.0},
            {"lon": 1.0, "lat": 1.0},
            {"lon": 0.0, "lat": 0.0},
        ],
    }
    open_way = {"type": "way", "geometry": closed["geometry"][:-1]}
    assert _way_polygon(closed) is not None
    assert _way_polygon(open_way) is None


def test_relation_polygon_stitches_outers_and_subtracts_islands():
    el = {
        "type": "relation",
        "members": [
            {
                "role": "outer",
                "geometry": [
                    {"lon": 0.0, "lat": 0.0},
                    {"lon": 4.0, "lat": 0.0},
                    {"lon": 4.0, "lat": 4.0},
                ],
            },
            {
                "role": "outer",
                "geometry": [
                    {"lon": 4.0, "lat": 4.0},
                    {"lon": 0.0, "lat": 4.0},
                    {"lon": 0.0, "lat": 0.0},
                ],
            },
            {
                "role": "inner",
                "geometry": [
                    {"lon": 1.0, "lat": 1.0},
                    {"lon": 2.0, "lat": 1.0},
                    {"lon": 2.0, "lat": 2.0},
                    {"lon": 1.0, "lat": 2.0},
                    {"lon": 1.0, "lat": 1.0},
                ],
            },
        ],
    }
    geom = _relation_polygon(el)
    assert geom is not None
    assert geom.area == 16.0 - 1.0


def test_relation_with_self_crossing_inner_ring_still_parses():
    # F-71: relation 19085227 (a wood on Cape Cod) has an inner ring that
    # crosses itself; the raw union raised a GEOS TopologyException and the
    # whole generation failed. The ring is made valid first: a bow tie
    # becomes two triangles, and the outer loses only their area.
    bow_tie = [(1.0, 1.0), (3.0, 3.0), (3.0, 1.0), (1.0, 3.0), (1.0, 1.0)]
    el = {
        "type": "relation",
        "members": [
            {
                "role": "outer",
                "geometry": [
                    {"lon": x, "lat": y}
                    for x, y in [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]
                ],
            },
            {"role": "inner", "geometry": [{"lon": x, "lat": y} for x, y in bow_tie]},
        ],
    }
    geom = _relation_polygon(el)
    assert geom is not None and geom.is_valid
    assert geom.area == pytest.approx(16.0 - 2.0)
