"""Road classes (F-61): `unclassified` ways are fetched and carved like the
other minor roads, and the UI's class list names exactly the classes the
backend carves (core.features carves only constants.ROAD_WIDTHS_MM)."""

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

import constants
from core.features import mm_to_m, road_depth_field
from core.osm import OsmRequest, build_query, parse_elements
from models.schemas import RoadsLayer

SETTINGS_JS = Path(__file__).resolve().parents[2] / "frontend/src/lib/settings.js"


def _way(tags, pts):
    return {
        "type": "way",
        "tags": tags,
        "geometry": [{"lon": x, "lat": y} for x, y in pts],
    }


def test_unclassified_is_in_the_defaults_and_fetched():
    assert constants.ROAD_WIDTHS_MM["unclassified"] == 0.5
    assert "unclassified" in RoadsLayer().classes
    assert RoadsLayer().etch["unclassified"].width_mm == 0.5
    q = build_query(
        box(-71.36, 41.45, -71.28, 41.52),
        OsmRequest(road_classes=tuple(constants.ROAD_WIDTHS_MM)),
    )
    assert "|unclassified|" in q
    # The Goat Island causeway: highway=unclassified, missed before F-61.
    out = parse_elements(
        [_way({"highway": "unclassified", "name": "Causeway"}, [(0, 0), (1, 1)])],
        OsmRequest(road_classes=("unclassified",)),
    )
    assert [c for c, _ in out.roads] == ["unclassified"]


def test_unclassified_is_carved_at_the_minor_width():
    px, scale_xy = 10.0, 0.0001  # 10 m cells, 1 mm per 10 m: one cell = 1 mm
    dem = np.full((20, 20), 50.0, dtype=np.float32)
    transform = from_origin(0.0, 200.0, px, px)
    road = LineString([(0.0, 105.0), (200.0, 105.0)])  # along row 9
    gdf = gpd.GeoDataFrame({"cls": ["unclassified"]}, geometry=[road], crs=32619)
    depth, mask = road_depth_field(dem, transform, gdf, scale_xy, 1.0, etch=None)
    assert mask[9].all()
    assert not mask[:5].any() and not mask[15:].any()
    # Default depth 0.4 mm -> 4 m here; the 0.5 mm width is floored to the
    # 1 mm cell (F-28 W-5), so the trench is one or two cells wide.
    assert depth.max() == np.float32(mm_to_m(constants.ROAD_DEPTH_MM, scale_xy, 1.0))
    assert 1 <= mask[:, 10].sum() <= 2


def test_ui_road_classes_match_the_backend():
    js = SETTINGS_JS.read_text(encoding="utf-8")
    block = js[
        js.index("ROAD_CLASSES = [") : js.index("];", js.index("ROAD_CLASSES = ["))
    ]
    assert re.findall(r"key: '(\w+)'", block) == list(constants.ROAD_WIDTHS_MM)
