"""Green space (F-72) and the small-feature cleanup (F-73). No network.

F-72: woods are off unless asked for, protected areas count (as ways and as
`type=boundary` relations) unless their protect_class says they protect
something other than nature. F-73: on a grid of 1 mm cells, patches and
ponds under the area minimum go back to terrain, a thin piece goes only
when it is also small, gaps under the gap width are filled, the sea is
never touched, and 0 turns each filter off."""

import numpy as np
import pytest
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import box
from shapely.ops import transform as shp_transform

import constants
from core.cleanup import (
    cells_touching,
    clean_mask,
    close_square,
    open_square,
    vertices_inside,
)
from core.dem import Grid
from core.features import build_feature_grid, cleanup_in_cells
from core.osm import OsmFeatures, OsmRequest, _is_green, build_query, parse_elements
from core.solids import LAND, PARKS, WATER, cell_ok_mask
from models.schemas import GenerateRequest

# --- F-72: what counts as green ---------------------------------------------

AREA = box(-70.7, 41.5, -69.9, 42.1)
SQ = [(0.0, 0.0), (0.001, 0.0), (0.001, 0.001), (0.0, 0.001), (0.0, 0.0)]


def _way(tags, pts=SQ):
    return {
        "type": "way",
        "tags": tags,
        "geometry": [{"lon": x, "lat": y} for x, y in pts],
    }


def test_woods_are_off_by_default_and_fetched_when_on():
    q = build_query(AREA, OsmRequest(parks=True))
    assert '"boundary"~"^(protected_area|national_park)$"' in q
    assert '["type"~"^(multipolygon|boundary)$"]' in q  # boundary relations too
    assert "wood" not in q and "forest" not in q
    q2 = build_query(AREA, OsmRequest(parks=True, woods=True))
    assert '"natural"~"^(wood)$"' in q2 and '"landuse"~"^(forest)$"' in q2
    elements = [_way({"natural": "wood"}), _way({"leisure": "park"})]
    assert len(parse_elements(elements, OsmRequest(parks=True)).parks) == 1
    assert len(parse_elements(elements, OsmRequest(parks=True, woods=True)).parks) == 2
    req = GenerateRequest(area={"type": "Polygon", "coordinates": []})
    assert req.layers.parks.woods is False


def test_protected_areas_count_unless_their_class_says_otherwise():
    assert _is_green({"boundary": "protected_area"})
    assert _is_green({"boundary": "national_park"})
    assert _is_green({"boundary": "protected_area", "protect_class": "5"})
    assert _is_green({"boundary": "protected_area", "protect_class": "1a"})
    # Resource, social and "other" classes are regulatory zones, not open land.
    assert not _is_green({"boundary": "protected_area", "protect_class": "12"})
    assert not _is_green({"boundary": "protected_area", "protect_class": "21"})
    assert not _is_green({"boundary": "protected_area", "protect_class": "98"})
    # The class rules the whole feature, whatever else it is tagged.
    assert not _is_green({"leisure": "nature_reserve", "protect_class": "12"})
    assert not _is_green({"landuse": "forest"})  # woods off by default
    assert _is_green({"landuse": "forest"}, woods=True)


def test_boundary_relation_parses_as_a_protected_area():
    # The Cape Cod National Seashore is a type=boundary relation: outer ways
    # plus a label node (no geometry), F-72.
    el = {
        "type": "relation",
        "tags": {
            "boundary": "protected_area",
            "protect_class": "5",
            "type": "boundary",
        },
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
            {"role": "label", "type": "node", "lat": 2.0, "lon": 2.0},
        ],
    }
    out = parse_elements([el], OsmRequest(parks=True))
    assert len(out.parks) == 1 and out.parks[0].area == 16.0
    el["tags"]["protect_class"] = "12"
    assert parse_elements([el], OsmRequest(parks=True)).parks == []


# --- F-73: the cell-grid cleanup --------------------------------------------


def test_cells_touching_and_vertices_inside_are_inverse():
    rng = np.random.default_rng(3)
    v = rng.random((15, 19)) < 0.3
    m = cells_touching(v)
    assert np.array_equal(cells_touching(vertices_inside(m)), m)
    assert np.all(vertices_inside(m)[v])  # every original vertex is inside


def test_opening_and_closing_work_in_whole_cells():
    m = np.zeros((12, 20), dtype=bool)
    m[2, 2:18] = True  # a strip one cell wide
    m[5:7, 2:18] = True  # two cells wide
    m[9:12, 2:18] = True  # three cells wide, on the grid's edge
    assert not open_square(m, 2)[2].any()
    assert np.array_equal(open_square(m, 2)[5:7], m[5:7])
    assert np.array_equal(open_square(m, 2)[9:12], m[9:12])
    assert not open_square(m, 3)[5:7].any()
    assert np.array_equal(open_square(m, 3)[9:12], m[9:12])  # the edge is no loss
    assert np.array_equal(open_square(m, 1), m)
    # Gaps: a one-cell gap between blocks fills at k = 2, a two-cell gap not.
    g = np.zeros((10, 20), dtype=bool)
    g[2:6, 2:6] = True
    g[2:6, 7:11] = True  # one-cell gap at column 6
    g[2:6, 13:17] = True  # two-cell gap at columns 11, 12
    c = close_square(g, 2)
    assert c[2:6, 6].all() and not c[2:6, 11:13].any()
    assert c.sum() == g.sum() + 4  # the fill is the gap, nothing else
    assert np.array_equal(
        close_square(g, 3), c | np.pad(np.ones((4, 2), bool), ((2, 4), (11, 7)))
    )
    # The grid's edge is never a gap: a block beside it keeps its shape.
    e = np.zeros((6, 6), dtype=bool)
    e[2:4, 1:5] = True
    assert np.array_equal(close_square(e, 3), e)


def test_a_thin_piece_goes_only_when_it_is_also_small():
    m = np.zeros((30, 80), dtype=bool)
    m[2, 2:72] = True  # a long strip one cell wide: 70 cells, a barrier beach
    m[10:16, 10:16] = True  # a block
    m[16:19, 12] = True  # a ragged edge: 3 cells hanging off the block
    m[25, 40:43] = True  # an isolated sliver of 3 cells
    out, counts = clean_mask(m, min_cells=10, strip_k=2, gap_k=0)
    assert counts == {"pieces": 3, "pieces_kept": 2}
    assert out[2, 2:72].all()  # long and thin survives
    assert np.array_equal(out[10:16, 10:16], m[10:16, 10:16])
    assert not out[16:19, 12].any()  # the ragged edge goes
    assert not out[25].any()  # the short sliver goes
    # No width limit: the ragged edge stays with its block; the isolated
    # sliver still goes as a small piece.
    out, _ = clean_mask(m, min_cells=10, strip_k=0, gap_k=0)
    assert out[16:19, 12].all() and not out[25].any()
    # No area minimum: nothing goes, thin or not.
    out, _ = clean_mask(m, min_cells=0, strip_k=2, gap_k=0)
    assert np.array_equal(out, m)


def test_named_pieces_stay_at_the_floor_only():
    # F-76: a piece a named feature touches is kept at or above the floor
    # even under the minimum; unnamed, the same piece goes; under the
    # floor, a name doesn't help.
    m = np.zeros((20, 20), dtype=bool)
    m[2:5, 2:5] = True  # 9 cells
    m[10:12, 10:12] = True  # 4 cells
    named = np.zeros_like(m)
    named[3, 3] = True
    named[10, 10] = True
    out, counts = clean_mask(
        m, min_cells=20, strip_k=0, gap_k=0, floor_cells=6, named=named
    )
    assert out[2:5, 2:5].all() and not out[10:12, 10:12].any()
    assert counts == {"pieces": 2, "pieces_kept": 1}
    out, _ = clean_mask(m, min_cells=20, strip_k=0, gap_k=0, floor_cells=6, named=None)
    assert not out.any()
    out, _ = clean_mask(m, min_cells=20, strip_k=0, gap_k=0, floor_cells=0, named=named)
    assert not out.any()  # no floor, no exception
    # A named shape still goes through the thin rule as before.
    s = np.zeros((20, 20), dtype=bool)
    s[5, 2:10] = True  # 8 cells, one cell wide
    named_s = np.zeros_like(s)
    named_s[5, 4] = True
    out, _ = clean_mask(
        s, min_cells=20, strip_k=2, gap_k=0, floor_cells=6, named=named_s
    )
    assert not out.any()
    out, _ = clean_mask(
        s, min_cells=20, strip_k=0, gap_k=0, floor_cells=6, named=named_s
    )
    assert out[5, 2:10].all()


def test_gap_fill_joins_patches_before_the_area_test():
    m = np.zeros((10, 20), dtype=bool)
    m[2:6, 2:6] = True
    m[2:6, 7:11] = True  # 16 + 16 cells with a one-cell gap
    out, counts = clean_mask(m, min_cells=20, strip_k=0, gap_k=2)
    assert out.sum() == 36 and counts == {"pieces": 2, "pieces_kept": 1}
    out, counts = clean_mask(m, min_cells=20, strip_k=0, gap_k=0)
    assert not out.any() and counts == {"pieces": 2, "pieces_kept": 0}


def test_thresholds_convert_to_whole_cells():
    # Cape Cod's grid: 0.345 mm cells.
    cc = cleanup_in_cells(
        dict(min_patch_mm2=4.02, min_pond_mm2=2.01, min_strip_mm=0.5, fill_gap_mm=0.84),
        px_m=110.0,
        scale_xy=0.345 / 110.0 / 1000.0,
    )
    assert cc.patch_cells == pytest.approx(4.02 / 0.345**2)
    assert cc.pond_cells == pytest.approx(2.01 / 0.345**2)
    assert cc.strip_k == 2  # one cell (0.345 mm) is narrower than 0.5 mm, two are not
    assert cc.gap_k == 3  # gaps of one or two cells (up to 0.69 mm) fill, three don't
    # Named features stay at the printability floor: 1.59 mm2 here is 13.3 cells.
    assert cc.floor_cells == pytest.approx(constants.CLEANUP_AREA_FLOOR_MM2 / 0.345**2)
    assert (
        cleanup_in_cells(
            dict(keep_named=False), 110.0, 0.345 / 110.0 / 1000.0
        ).floor_cells
        == 0
    )
    # On a coarse grid the floor is a 2 x 2 block of cells.
    assert cleanup_in_cells(dict(keep_named=True), 10.0, 1e-4).floor_cells == 4
    # An exact multiple stays: 0.5 mm on 0.25 mm cells is two cells, not three.
    assert (
        cleanup_in_cells(dict(min_strip_mm=0.5), 10.0, 0.25 / 10.0 / 1000.0).strip_k
        == 2
    )
    assert cleanup_in_cells(
        dict(min_patch_mm2=0, min_strip_mm=0, keep_named=False), 10.0, 1e-4
    ) == cleanup_in_cells(None, 10.0, 1e-4)


# --- F-73 end to end: a flat grid of 1 mm cells with a bay, ponds and parks --

EPSG = 32619
PX_M = 10.0
N = 41  # vertices each way
X0, Y0 = 300000.0, 4600000.0
TRANSFORM = from_origin(X0, Y0, PX_M, PX_M)
SCALE_XY = 1.0 / PX_M / 1000.0  # one cell prints at exactly 1 mm
_to_wgs = Transformer.from_crs(EPSG, 4326, always_xy=True).transform


def _pix_box(c0, r0, c1, r1):
    """A UTM box in pixel coordinates (vertex (r, c) is the pixel's centre at
    (c + 0.5, r + 0.5)), as WGS84."""
    return shp_transform(
        _to_wgs, box(X0 + c0 * PX_M, Y0 - r1 * PX_M, X0 + c1 * PX_M, Y0 - r0 * PX_M)
    )


def _run(cleanup, named=False):
    dem = np.full((N, N), 50.0, dtype=np.float32)
    dem[:, :5] = 0.0  # the bay, at sea level
    dem[20, 5:15] = 0.0  # a tidal creek one vertex wide
    poly_utm = box(X0, Y0 - N * PX_M, X0 + N * PX_M, Y0).buffer(5.0)
    grid = Grid(dem=dem, transform=TRANSFORM, px_m=PX_M, epsg=EPSG, poly_utm=poly_utm)
    osm = OsmFeatures(
        # Lakes rasterize with all_touched: insets keep them to these vertices.
        lakes=[_pix_box(25.2, 8.2, 30.8, 13.8), _pix_box(30.2, 30.2, 30.8, 30.8)],
        # Parks rasterize by vertex centre: vertex cols 10..15 and 18..23
        # (a gap of two vertices, one cell), and one vertex at (35, 30).
        parks=[
            _pix_box(10, 2, 16, 8),
            _pix_box(18, 2, 24, 8),
            _pix_box(30, 35, 31, 36),
        ],
        # With `named`, the one-vertex pond and park carry names (F-76).
        lake_names=[None, "Little Pond"] if named else [],
        park_names=[None, None, "Pocket Park"] if named else [],
    )
    water = dict(sea=True, lakes=True, streams=False, sea_level_m=0.5, recess_mm=0.6)
    return build_feature_grid(
        grid,
        osm,
        SCALE_XY,
        1.0,
        water,
        None,
        dict(recess_mm=0.4),
        None,
        cell_ok_mask(dem),
        cleanup=cleanup,
    )


def test_small_patches_and_ponds_go_back_to_terrain_and_the_sea_stays():
    fg = _run(dict(min_patch_mm2=6, min_pond_mm2=6, min_strip_mm=0, fill_gap_mm=1.5))
    cls, z_flat, z_carved = fg.cell_class, fg.z_flat, fg.z_carved
    # The big pond (49 cells) prints as water on its plane, recessed 0.6 mm = 6 m.
    assert np.all(cls[7:14, 24:31] == WATER)
    assert z_flat[10, 27] == 50.0 and z_carved[10, 27] == pytest.approx(44.0)
    # The one-vertex pond (4 cells, under 6 mm2) is terrain again, uncarved.
    assert np.all(cls[29:31, 29:31] == LAND) and z_carved[30, 30] == 50.0
    assert fg.counts["lakes"] == 2
    assert fg.counts["ponds_kept"] == 1 and fg.counts["ponds_dropped"] == 1
    # The sea, creek included, is never cleaned: a two-cell strip of water.
    assert np.all(cls[:, :4] == WATER) and np.all(cls[19:21, 5:14] == WATER)
    # The two parks stay, recessed 0.4 mm = 4 m, and the one-cell gap between
    # them (1 mm, under the 1.5 mm gap width) is filled and carved too.
    assert np.all(cls[1:8, 9:16] == PARKS) and np.all(cls[1:8, 17:24] == PARKS)
    assert np.all(cls[1:8, 16] == PARKS)
    assert z_carved[4, 12] == pytest.approx(46.0) and z_carved[4, 16] == pytest.approx(
        46.0
    )
    # The one-vertex park (4 cells) is terrain again, uncarved.
    assert np.all(cls[34:36, 29:31] == LAND) and z_carved[35, 30] == 50.0
    assert fg.counts["green_patches"] == 3 and fg.counts["green_patches_kept"] == 1


def test_named_pond_and_park_stay_at_the_floor():
    # The same one-vertex pond and park (4 cells, under the 6 mm2 minimums)
    # stay when named: 4 cells is the floor on a grid of 1 mm cells.
    strict = dict(min_patch_mm2=6, min_pond_mm2=6, min_strip_mm=0, fill_gap_mm=1.5)
    fg = _run(strict, named=True)
    assert np.all(fg.cell_class[29:31, 29:31] == WATER)
    assert np.all(fg.cell_class[34:36, 29:31] == PARKS)
    assert fg.z_carved[30, 30] == pytest.approx(44.0)
    assert fg.z_carved[35, 30] == pytest.approx(46.0)
    assert fg.counts["ponds_dropped"] == 0 and fg.counts["green_patches_kept"] == 2
    # Keep named features off: back to the strict rule.
    fg = _run(dict(strict, keep_named=False), named=True)
    assert np.all(fg.cell_class[29:31, 29:31] == LAND)
    assert np.all(fg.cell_class[34:36, 29:31] == LAND)


def test_zero_turns_each_filter_off():
    fg = _run(dict(min_patch_mm2=0, min_pond_mm2=0, min_strip_mm=0, fill_gap_mm=0))
    cls = fg.cell_class
    assert np.all(cls[29:31, 29:31] == WATER) and fg.counts["ponds_dropped"] == 0
    assert np.all(cls[34:36, 29:31] == PARKS)
    assert np.all(cls[1:8, 16] == LAND)  # the gap stays open
    assert fg.counts["green_patches_kept"] == 3
    # No cleanup at all behaves the same.
    assert np.array_equal(_run(None).cell_class, cls)


def test_request_defaults_are_the_printability_floors():
    c = GenerateRequest(area={"type": "Polygon", "coordinates": []}).layers.cleanup
    assert c.min_patch_mm2 == c.min_pond_mm2 == pytest.approx((3 * 0.42) ** 2)
    assert c.min_strip_mm == 0.5 == min(constants.ROAD_WIDTHS_MM.values())
    assert c.fill_gap_mm == pytest.approx(0.84)
