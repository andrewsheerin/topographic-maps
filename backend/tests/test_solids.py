"""The heightfield-solid builder: every part the app prints is one of these,
so each must be a watertight, outward-facing solid (F-16/F-19/F-20) with
exact dimensions."""

import numpy as np
import pytest

from core.solids import (
    LAND,
    PARKS,
    ROADS,
    WATER,
    _pinches,
    build_solid,
    cell_ok_mask,
    check_solid,
    erode_id_pinches,
    resolve_part_pinches,
)

CELL_MM = 10.0


def _grid(H, W):
    x = np.arange(W, dtype=float) * CELL_MM
    y = (H - 1 - np.arange(H, dtype=float)) * CELL_MM
    return x, y


def _terrain(dem_mm, base_mm=2.0):
    """A terrain-like solid: finite cells of `dem_mm` on top, the plate below."""
    H, W = dem_mm.shape
    x, y = _grid(H, W)
    cells = np.where(cell_ok_mask(dem_mm), 0, -1).astype(np.int32)
    top = np.where(np.isfinite(dem_mm), dem_mm + base_mm, 0.0)
    solid = build_solid(cells, x, y, top_v=top, bot_v=np.zeros((H, W)))
    check_solid(solid.mesh, "test")
    return solid


def test_flat_dem_seals_to_exact_slab():
    dem = np.zeros((5, 7), dtype=np.float32)
    solid = _terrain(dem, base_mm=2.0)
    m = solid.mesh
    assert m.is_watertight and m.is_winding_consistent
    assert m.euler_number == 2  # one closed body
    assert m.volume == pytest.approx(60.0 * 40.0 * 2.0, rel=1e-9)
    ext = m.bounds[1] - m.bounds[0]
    assert ext[0] == pytest.approx(60.0) and ext[1] == pytest.approx(40.0)
    assert ext[2] == pytest.approx(2.0)
    assert solid.n_top_faces == 2 * 4 * 6
    # Faces are [top, bottom, walls]; the top faces point up.
    top_normals = m.face_normals[: solid.n_top_faces]
    assert np.all(top_normals[:, 2] > 0.99)


def test_orientation_x_east_y_north():
    # Column 0 is west (x = 0), row 0 is north (largest y).
    dem = np.zeros((3, 4), dtype=np.float32)
    solid = _terrain(dem)
    r, c = solid.top_rows, solid.top_cols
    v = solid.mesh.vertices[: len(r)]
    assert np.all(v[c == 0, 0] == 0.0)
    assert np.all(v[r == 0, 1] == 2 * CELL_MM)


def test_nodata_regions_crop_and_seal():
    rng = np.random.default_rng(42)
    dem = rng.uniform(0.0, 50.0, size=(20, 30)).astype(np.float32)
    dem[:8, 12:] = np.nan  # a bay
    dem[15:, :5] = np.nan  # offshore corner
    m = _terrain(dem, 3.0).mesh
    assert m.euler_number == 2
    assert len(m.vertices) < 2 * 20 * 30


def test_islands_are_separate_closed_bodies():
    dem = np.full((10, 16), np.nan, dtype=np.float32)
    dem[1:5, 1:6] = 10.0
    dem[6:9, 10:15] = 5.0
    m = _terrain(dem).mesh
    assert m.euler_number == 4  # two sphere-topology bodies


def test_diagonal_pinch_cells_still_seal():
    dem = np.full((3, 3), 10.0, dtype=np.float32)
    dem[0, 2] = np.nan
    dem[2, 0] = np.nan
    _terrain(dem)  # check_solid would raise


def test_nan_speckle_fuzz_always_seals():
    rng = np.random.default_rng(3)
    dem = rng.uniform(0.0, 300.0, size=(60, 60)).astype(np.float32)
    dem[rng.random(dem.shape) < 0.35] = np.nan
    _terrain(dem, 1.5)


def test_feature_part_fills_between_two_surfaces():
    # A road-like part: a 2-cell-wide band, top = uncarved surface, bottom =
    # carved surface minus the embed. Positive thickness everywhere.
    H, W = 6, 9
    x, y = _grid(H, W)
    flat = np.full((H, W), 5.0)
    carved = flat.copy()
    carved[2:5, :] -= 0.5
    cells = np.full((H - 1, W - 1), -1, dtype=np.int32)
    cells[2:4, :] = 0
    solid = build_solid(cells, x, y, top_v=flat, bot_v=carved - 0.1)
    check_solid(solid.mesh, "roads")
    m = solid.mesh
    assert m.euler_number == 2
    # Volume: 2 rows x 8 cols of cells, 0.6 mm thick.
    assert m.volume == pytest.approx(2 * 8 * CELL_MM**2 * 0.6, rel=1e-9)


def test_many_bodies_with_per_cell_heights():
    # Two adjacent buildings with different roofs: two closed bodies,
    # volumes exactly footprint x height each.
    H, W = 5, 7
    x, y = _grid(H, W)
    ids = np.full((H - 1, W - 1), -1, dtype=np.int32)
    ids[1:3, 1:3] = 0  # 2x2 cells
    ids[1:3, 3:4] = 1  # 2x1 cells, sharing a wall with building 0
    roof = np.where(ids == 0, 9.0, 13.0)
    floor = np.full_like(roof, 1.0)
    solid = build_solid(ids, x, y, top_c=roof, bot_c=floor)
    check_solid(solid.mesh, "buildings")
    m = solid.mesh
    assert m.euler_number == 4
    assert m.volume == pytest.approx(
        4 * CELL_MM**2 * 8.0 + 2 * CELL_MM**2 * 12.0, rel=1e-9
    )
    assert m.bounds[1][2] == pytest.approx(13.0)


def test_resolve_part_pinches_keeps_a_diagonal_line_connected():
    # A 1-cell-wide diagonal stream is nothing but pinches; the class grows
    # by one cell at each step instead of breaking into dots.
    cls = np.full((8, 8), LAND, dtype=np.int8)
    for i in range(8):
        cls[i, i] = WATER
    out = resolve_part_pinches(cls)
    water = out == WATER
    assert water.sum() > 8  # grew, never shrank
    H, W = water.shape
    x, y = _grid(H + 1, W + 1)
    cells = np.where(water, 0, -1).astype(np.int32)
    solid = build_solid(
        cells, x, y, top_v=np.ones((H + 1, W + 1)), bot_v=np.zeros((H + 1, W + 1))
    )
    check_solid(solid.mesh, "water")
    assert solid.mesh.euler_number == 2  # one connected body


def test_resolve_part_pinches_priority():
    # A two-class checkerboard is a pinch for both classes; the higher one
    # (roads) is resolved first and takes a water cell.
    cls = np.full((3, 3), LAND, dtype=np.int8)
    cls[0, 0] = cls[1, 1] = WATER
    cls[0, 1] = cls[1, 0] = ROADS
    out = resolve_part_pinches(cls)
    assert (out == ROADS).sum() == 3
    assert (out == WATER).sum() == 1
    # A parks pair boxed in by two different higher classes can't grow: it
    # loses a cell instead, and the higher classes are untouched.
    cls = np.full((3, 3), LAND, dtype=np.int8)
    cls[0, 0] = cls[1, 1] = PARKS
    cls[0, 1] = WATER
    cls[1, 0] = ROADS
    out = resolve_part_pinches(cls)
    assert (out == PARKS).sum() == 1
    assert out[0, 1] == WATER and out[1, 0] == ROADS


def test_erode_id_pinches_only_touches_same_id_corners():
    ids = np.full((3, 3), -1, dtype=np.int32)
    ids[0, 0] = ids[1, 1] = 4  # same building, corner touch -> one goes
    ids[2, 2] = 7
    ids[1, 2] = 7  # a different building nearby stays intact
    out = erode_id_pinches(ids)
    assert (out == 4).sum() == 1
    assert (out == 7).sum() == 2


def test_check_solid_rejects_inverted():
    H, W = 3, 3
    x, y = _grid(H, W)
    cells = np.zeros((H - 1, W - 1), dtype=np.int32)
    # Top below bottom: negative volume.
    solid = build_solid(cells, x, y, top_v=np.zeros((H, W)), bot_v=np.ones((H, W)))
    with pytest.raises(RuntimeError, match="volume"):
        check_solid(solid.mesh, "x")


def test_resolve_part_pinches_ends_when_a_dropped_cell_could_regrow():
    # A parks pair boxed in by water and a road loses a cell; that cell is
    # then the only way to join a second parks pinch. It used to grow back,
    # recreate the first pinch and loop until the round limit raised
    # "Could not make the feature parts manifold" (Newport, 2026-12-11).
    cls = np.full((4, 4), LAND, dtype=np.int8)
    cls[0, 0] = cls[1, 1] = cls[1, 2] = cls[2, 1] = PARKS
    cls[0, 1] = WATER
    cls[1, 0] = cls[2, 2] = ROADS
    out = resolve_part_pinches(cls)
    for k in (PARKS, WATER, ROADS):
        nw_se, ne_sw = _pinches(out == k)
        assert len(nw_se) == 0 and len(ne_sw) == 0
    assert (out == ROADS).sum() == 2 and (out == WATER).sum() == 1


def test_resolve_part_pinches_never_grows_outside_the_print():
    # A diagonal water pair whose only land neighbour is outside the area
    # (not printable) loses a cell rather than growing off the model.
    cls = np.full((3, 3), LAND, dtype=np.int8)
    cls[0, 0] = cls[1, 1] = WATER
    cls[1, 0] = ROADS
    cell_ok = np.ones((3, 3), dtype=bool)
    cell_ok[0, 1] = False
    out = resolve_part_pinches(cls, cell_ok)
    assert out[0, 1] == LAND
    assert (out == WATER).sum() == 1
