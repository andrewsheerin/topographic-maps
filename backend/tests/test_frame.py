"""Tests for the clean-edge clip (F-35/F-36) and exact print size (F-37):
the inscribed-rectangle search, the pre-mesh DEM clip that gives straight
edges, and the scale rule that makes the long side hit the target exactly."""

import numpy as np
import pytest
from rasterio.transform import from_origin

from core.pipeline import _clip_clean_rect, _scale_xy_from_extent, clip_and_scale
from core.solids import (
    build_solid,
    cell_ok_mask,
    check_solid,
    largest_true_rect,
    largest_true_rect_with_aspect,
)

PX_M = 30.0
SCALE_XY = 0.0001
Z_SCALE = 1.0


def _surface(dem, scale_xy):
    H, W = dem.shape
    cell_mm = PX_M * scale_xy * 1000.0
    x = np.arange(W) * cell_mm
    y = (H - 1 - np.arange(H)) * cell_mm
    cells = np.where(cell_ok_mask(dem), 0, -1).astype(np.int32)
    top = np.where(np.isfinite(dem), dem * 0.0 + 2.0, 0.0)
    solid = build_solid(cells, x, y, top_v=top, bot_v=np.zeros((H, W)))
    check_solid(solid.mesh, "test")
    return solid.mesh


def test_largest_true_rect_on_skewed_footprint():
    h, w = 40, 60
    mask = np.zeros((h, w), dtype=bool)
    for r in range(h):
        shift = r // 4  # ~14 degree shear
        mask[r, shift : shift + 40] = True
    r0, r1, c0, c1 = largest_true_rect(mask)
    assert mask[r0 : r1 + 1, c0 : c1 + 1].all()
    area = (r1 - r0 + 1) * (c1 - c0 + 1)
    assert area >= 0.6 * mask.sum() * 0.5


def test_largest_true_rect_exact_on_simple_block():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:9, 3:8] = True
    assert largest_true_rect(mask) == (2, 8, 3, 7)


def test_largest_true_rect_raises_on_empty():
    with pytest.raises(RuntimeError, match="clean-edge clip"):
        largest_true_rect(np.zeros((5, 5), dtype=bool))


def _skewed_dem():
    h, w = 30, 30
    dem = np.full((h, w), np.nan, dtype=np.float32)
    for r in range(h):
        shift = r // 5
        dem[r, shift : shift + 22] = 100.0 + r
    return dem


def test_clip_clean_rect_yields_fully_finite_rectangle():
    dem = _skewed_dem()
    transform = from_origin(0.0, 30 * PX_M, PX_M, PX_M)
    dem2, t2 = _clip_clean_rect(dem, transform)
    assert np.isfinite(dem2).all()
    assert dem2.shape[0] >= 2 and dem2.shape[1] >= 2
    assert t2.c >= transform.c and t2.f <= transform.f
    assert t2.a == transform.a and t2.e == transform.e


def test_clipped_mesh_has_straight_edges_and_seals():
    dem = _skewed_dem()
    transform = from_origin(0.0, 30 * PX_M, PX_M, PX_M)
    dem2, _ = _clip_clean_rect(dem, transform)
    solid = _surface(dem2, SCALE_XY)
    h2, w2 = dem2.shape
    cell = PX_M * SCALE_XY * 1000.0
    x, y = solid.vertices[:, 0], solid.vertices[:, 1]
    assert x.min() == pytest.approx(0.0)
    assert x.max() == pytest.approx((w2 - 1) * cell)
    assert y.min() == pytest.approx(0.0)
    assert y.max() == pytest.approx((h2 - 1) * cell)
    # Full-grid mesh: every vertex used twice (top + bottom).
    assert len(solid.vertices) == 2 * h2 * w2


def test_aspect_rect_square_on_shear_is_exactly_square():
    h, w = 40, 60
    mask = np.zeros((h, w), dtype=bool)
    for r in range(h):
        shift = r // 4
        mask[r, shift : shift + 40] = True
    r0, r1, c0, c1 = largest_true_rect_with_aspect(mask, 1.0)
    assert (r1 - r0) == (c1 - c0)
    assert mask[r0 : r1 + 1, c0 : c1 + 1].all()
    tr, tc = np.nonzero(mask)
    assert abs((r0 + r1) / 2 - tr.mean()) < 6
    assert abs((c0 + c1) / 2 - tc.mean()) < 6


def test_aspect_rect_exact_on_full_mask():
    mask = np.ones((10, 20), dtype=bool)
    r0, r1, c0, c1 = largest_true_rect_with_aspect(mask, 1.0)
    assert (r1 - r0 + 1, c1 - c0 + 1) == (10, 10)
    r0, r1, c0, c1 = largest_true_rect_with_aspect(mask, 2.0)
    assert (r1 - r0 + 1, c1 - c0 + 1) == (10, 20)


def test_aspect_rect_raises_when_nothing_fits():
    with pytest.raises(RuntimeError, match="requested shape"):
        largest_true_rect_with_aspect(np.zeros((5, 5), dtype=bool), 1.0)


def test_clip_and_scale_dims_govern_exact_print_size():
    dem = _skewed_dem()
    transform = from_origin(0.0, 30 * PX_M, PX_M, PX_M)
    dem2, t2, scale_xy = clip_and_scale(
        dem,
        transform,
        PX_M,
        target_max_mm=999.0,
        clean_edges=True,
        clip_width_mm=150.0,
        clip_height_mm=150.0,
    )
    assert np.isfinite(dem2).all()
    h2, w2 = dem2.shape
    assert h2 == w2
    solid = _surface(dem2, scale_xy)
    ext = solid.bounds[1] - solid.bounds[0]
    assert ext[0] == pytest.approx(150.0)
    assert ext[1] == pytest.approx(150.0)


def test_clip_and_scale_rejects_partial_dims():
    dem = _skewed_dem()
    transform = from_origin(0.0, 30 * PX_M, PX_M, PX_M)
    with pytest.raises(RuntimeError, match="BOTH width and height"):
        clip_and_scale(
            dem, transform, PX_M, 200.0, True, clip_width_mm=150.0, clip_height_mm=None
        )
    with pytest.raises(RuntimeError, match="Straight edges"):
        clip_and_scale(
            dem,
            transform,
            PX_M,
            200.0,
            False,
            clip_width_mm=150.0,
            clip_height_mm=150.0,
        )


def test_cropped_area_with_empty_margin_still_hits_target():
    # The working grid carries empty cells around a cropped area (a town
    # outline); the scale must come from the cells that mesh, not the grid.
    dem = np.full((50, 70), np.nan, dtype=np.float32)
    dem[5:40, 7:60] = 120.0  # 35 x 53 vertices -> 34 x 52 cells
    dem[5, 7] = np.nan  # a lone corner: no cell, must not count
    transform = from_origin(0.0, 50 * PX_M, PX_M, PX_M)
    dem2, t2, scale_xy = clip_and_scale(dem, transform, PX_M, 100.0, False, None, None)
    assert dem2.shape == (35, 53)
    solid = _surface(dem2, scale_xy)
    ext = solid.bounds[1] - solid.bounds[0]
    assert ext[0] == pytest.approx(100.0)
    assert ext[1] == pytest.approx(100.0 * 34 / 52)
    # The transform moved with the crop: the first kept column is col 7.
    assert t2.c == pytest.approx(7 * PX_M)


def test_target_max_size_is_hit_exactly():
    # F-37 regression: a 100 mm target printed 99.65 mm because the scale
    # divided by the pixel count while the mesh spans pixel-centre intervals.
    dem = np.full((143, 286), 500.0, dtype=np.float32)
    transform = from_origin(0.0, 143 * PX_M, PX_M, PX_M)
    scale_xy = _scale_xy_from_extent(dem, transform, 100.0)
    solid = _surface(dem, scale_xy)
    ext = solid.bounds[1] - solid.bounds[0]
    assert ext[0] == pytest.approx(100.0)  # long side == target
    assert ext[1] == pytest.approx(100.0 * 142 / 285)
