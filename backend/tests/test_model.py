"""End to end on a synthetic area, no network: features -> parts -> exports.

The worked example (F-5): a 41 x 61 grid of 10 m cells (600 m x 400 m) with
a linear 0..60 m slope, printed at 200 mm with 2x vertical exaggeration.
  mm per metre = 200 / 600 = 1/3
  cell          = 10 m -> 3.3333 mm
  relief 60 m   -> 60 * 2 * (1/3) = 40 mm above the 2 mm base
A lake, a road, a park and two buildings sit on it; every part must be
watertight, fit the recess it fills, and come back from STL and 3MF with the
same dimensions."""

import json
import struct

import numpy as np
import pytest
import trimesh
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import LineString, box
from shapely.ops import transform as shp_transform

import constants
from core.dem import Grid
from core.features import build_feature_grid
from core.model import (
    band_indices,
    build_model,
    colors_used,
    export_3mf_bytes,
    export_stl_bytes,
)
from core.osm import Building, OsmFeatures
from core.solids import PARKS, ROADS, WATER, cell_ok_mask
from core.stl import read_stl
from core.threemf import read_3mf
from core.viewer import MAGIC, viewer_payload

EPSG = 32619
PX_M = 10.0
H, W = 41, 61
X0, Y0 = 300000.0, 4600000.0  # top-left corner, UTM metres
TRANSFORM = from_origin(X0, Y0, PX_M, PX_M)
TARGET_MM = 200.0
Z_SCALE = 2.0
BASE_MM = 2.0
MM_PER_M = TARGET_MM / ((W - 1) * PX_M)  # 1/3
_to_wgs = Transformer.from_crs(EPSG, 4326, always_xy=True).transform

COLORS = {
    "terrain": "#D9CBA3",
    "water": "#3B7DD8",
    "roads": "#444444",
    "parks": "#6FA85C",
    "buildings": "#B0B0B0",
}
BANDS = [
    {"upto_m": 20.0, "color": "#AABB88"},
    {"upto_m": 40.0, "color": "#889966"},
    {"upto_m": None, "color": "#667744"},
]


def _utm_box(c0, r0, c1, r1):
    """A UTM box over cells cols c0..c1, rows r0..r1 (pixel edges)."""
    return box(X0 + c0 * PX_M, Y0 - r1 * PX_M, X0 + c1 * PX_M, Y0 - r0 * PX_M)


def _wgs(geom):
    return shp_transform(_to_wgs, geom)


def _grid():
    cols = np.arange(W, dtype=np.float32)
    dem = np.tile(cols * (60.0 / (W - 1)), (H, 1))  # 0 m west -> 60 m east
    poly_utm = _utm_box(0, 0, W, H).buffer(5.0)
    return Grid(dem=dem, transform=TRANSFORM, px_m=PX_M, epsg=EPSG, poly_utm=poly_utm)


def _osm():
    lake = _wgs(_utm_box(10, 10, 20, 18))  # cols 10..20, rows 10..18 (pixel edges)
    road = _wgs(
        LineString(
            [(X0 + 0.5 * PX_M, Y0 - 30.5 * PX_M), (X0 + 60.5 * PX_M, Y0 - 30.5 * PX_M)]
        )
    )
    park = _wgs(_utm_box(35, 2, 55, 8))
    # Cell (i, j) is centred at pixel coords (j+1, i+1); boxes on half-pixel
    # edges make the cell membership unambiguous.
    b1 = Building(_wgs(_utm_box(40.5, 20.5, 44.5, 24.5)), 12.0, "height")  # 4x4 cells
    b2 = Building(
        _wgs(_utm_box(44.5, 20.5, 46.5, 24.5)), 30.0, "levels"
    )  # 2x4, touching
    tiny = Building(_wgs(_utm_box(50, 30, 50.2, 30.2)), 9.0, "default")  # < 1 cell
    return OsmFeatures(
        roads=[("primary", road)],
        lakes=[lake],
        streams=[],
        buildings=[b1, b2, tiny],
        parks=[park],
    )


def _layers():
    water = dict(
        sea=False,
        lakes=True,
        streams=False,
        named_only=True,
        sea_level_m=0.5,
        recess_mm=0.6,
        stream_widths_mm=dict(constants.STREAM_WIDTHS_MM),
        stream_depth_mm=0.4,
    )
    roads = dict(
        classes=["primary"], etch={"primary": {"width_mm": 1.0, "depth_mm": 0.5}}
    )
    parks = dict(recess_mm=0.4)
    buildings = dict(min_footprint_mm2=1.0, height_scale=1.0, min_height_mm=0.0)
    return water, roads, parks, buildings


@pytest.fixture(scope="module")
def built():
    grid = _grid()
    scale_xy = MM_PER_M / 1000.0
    water, roads, parks, buildings = _layers()
    fg = build_feature_grid(
        grid,
        _osm(),
        scale_xy,
        Z_SCALE,
        water,
        roads,
        parks,
        buildings,
        cell_ok_mask(grid.dem),
    )
    model = build_model(
        grid,
        fg,
        scale_xy=scale_xy,
        z_scale=Z_SCALE,
        base_mm=BASE_MM,
        buildings=buildings,
        dataset="USGS10m",
        settings={},
    )
    return grid, fg, model


def test_features_on_the_grid(built):
    grid, fg, _ = built
    # Lake: flattened to one plane, recessed by 0.6 mm -> 0.6 / (1/3 * 2) = 0.9 m
    lake = fg.z_flat[11:18, 11:20]
    assert np.all(lake == lake[0, 0])
    assert np.allclose(
        fg.z_flat[11:18, 11:20] - fg.z_carved[11:18, 11:20], 0.9, atol=1e-5
    )
    # Road: 0.5 mm deep -> 0.75 m along row 30, where no lake.
    assert np.allclose(fg.z_flat[30, 25:35] - fg.z_carved[30, 25:35], 0.75, atol=1e-5)
    # Park: 0.4 mm -> 0.6 m.
    assert np.allclose(fg.z_flat[4, 40:50] - fg.z_carved[4, 40:50], 0.6, atol=1e-5)
    # Untouched land keeps its elevation.
    assert fg.z_carved[2, 2] == grid.dem[2, 2]
    # Cell classes: lake cells water, the road row roads, park cells parks.
    assert np.all(fg.cell_class[12:16, 12:18] == WATER)
    assert np.all(fg.cell_class[30, 25:35] == ROADS)
    assert np.all(fg.cell_class[4, 40:50] == PARKS)
    # Buildings: two kept (4x4 and 2x4 cells), the sub-cell one dropped.
    assert len(fg.buildings) == 2
    assert sorted(b.cells for b in fg.buildings) == [8, 16]
    assert fg.counts["buildings"] == 2 and fg.counts["buildings_fetched"] == 3


def test_model_dimensions_are_exact(built):
    _, fg, model = built
    sx, sy, sz = model.size_mm
    assert sx == pytest.approx(TARGET_MM)  # long side hits the target exactly
    assert sy == pytest.approx(TARGET_MM * (H - 1) / (W - 1))
    assert model.cell_mm == pytest.approx(PX_M * MM_PER_M)
    terrain = model.part("terrain").mesh
    z0 = float(np.nanmin(fg.z_carved))
    top = terrain.vertices[:, 2].max()
    assert top == pytest.approx((60.0 - z0) * Z_SCALE * MM_PER_M + BASE_MM)
    assert terrain.vertices[:, 2].min() == 0.0  # sits on the plate
    assert model.elevation_to_mm(z0) == pytest.approx(BASE_MM)


def test_every_part_is_watertight_and_fits_its_recess(built):
    _, fg, model = built
    keys = [p.key for p in model.parts]
    assert keys == ["terrain", "water", "roads", "parks", "buildings"]
    for p in model.parts:
        assert (
            p.mesh.is_watertight and p.mesh.is_winding_consistent and p.mesh.volume > 0
        )
    water = model.part("water").mesh
    # At an interior lake vertex (row 12, col 12) the water part's top is the
    # lake plane (flush with the uncarved surface) and its bottom reaches the
    # embed below the carved terrain.
    at = water.vertices[
        np.isclose(water.vertices[:, 0], 12 * model.cell_mm)
        & np.isclose(water.vertices[:, 1], (H - 1 - 12) * model.cell_mm)
    ]
    assert len(at) == 2
    plane_mm = model.elevation_to_mm(float(fg.z_flat[12, 12]))
    carved_mm = model.elevation_to_mm(float(fg.z_carved[12, 12]))
    assert at[:, 2].max() == pytest.approx(plane_mm)
    assert at[:, 2].min() == pytest.approx(carved_mm - constants.PART_EMBED_MM)
    assert plane_mm - carved_mm == pytest.approx(0.6)  # the 0.6 mm recess


def test_building_heights(built):
    _, fg, model = built
    b = model.part("buildings")
    assert b.info["count"] == 2
    roofs = np.unique(np.round(b.mesh.vertices[:, 2], 6))
    tall = max(fg.buildings, key=lambda s: s.height_m)
    expected_roof = (
        model.elevation_to_mm(tall.ground_mean_m) + 30.0 * Z_SCALE * MM_PER_M
    )
    assert np.any(np.isclose(roofs, expected_roof, atol=1e-6))
    short = min(fg.buildings, key=lambda s: s.height_m)
    expected_roof2 = (
        model.elevation_to_mm(short.ground_mean_m) + 12.0 * Z_SCALE * MM_PER_M
    )
    assert np.any(np.isclose(roofs, expected_roof2, atol=1e-6))
    assert b.mesh.euler_number == 4  # two closed bodies


def test_stl_export_reloads_watertight_and_to_scale(built):
    _, _, model = built
    data = export_stl_bytes(model, ["terrain", "buildings"])
    assert data[:80].rstrip(b"\0").startswith(b"Topo Maps")
    mesh = read_stl(data)
    assert mesh.is_watertight
    ext = mesh.bounds[1] - mesh.bounds[0]
    assert ext[0] == pytest.approx(TARGET_MM, abs=1e-3)
    assert ext[1] == pytest.approx(model.size_mm[1], abs=1e-3)
    assert ext[2] == pytest.approx(model.size_mm[2], abs=1e-3)


def _solids_from_3mf(data):
    return {
        p.name: (p, trimesh.Trimesh(p.vertices_mm, p.faces, process=False))
        for p in read_3mf(data)
    }


def test_3mf_feature_mode_has_named_colored_watertight_parts(built):
    _, _, model = built
    include = ["terrain", "water", "roads", "parks", "buildings"]
    data = export_3mf_bytes(
        model, mode="feature", colors=COLORS, bands=None, include=include
    )
    parts = _solids_from_3mf(data)
    assert list(parts) == ["Terrain", "Water", "Roads", "Parks", "Buildings"]
    for name, (p, m) in parts.items():
        assert m.is_watertight and m.volume > 0, name
        assert p.color == COLORS[name.lower()].upper()
        assert set(p.face_colors) == {p.color}
    ext = parts["Terrain"][1].bounds[1] - parts["Terrain"][1].bounds[0]
    assert ext[0] == pytest.approx(TARGET_MM, abs=1e-3)
    assert (
        colors_used(model, mode="feature", colors=COLORS, bands=None, include=include)
        == 5
    )
    assert (
        colors_used(
            model,
            mode="feature",
            colors={**COLORS, "roads": COLORS["buildings"]},
            bands=None,
            include=include,
        )
        == 4
    )


def test_3mf_elevation_mode_bands_the_terrain_only(built):
    _, fg, model = built
    include = ["terrain", "water"]
    data = export_3mf_bytes(
        model, mode="elevation", colors=COLORS, bands=BANDS, include=include
    )
    parts = _solids_from_3mf(data)
    terrain, _ = parts["Terrain"]
    n_top = model.part("terrain").n_top_faces
    top_colors = set(terrain.face_colors[:n_top])
    assert top_colors == {b["color"] for b in BANDS}  # the slope spans all bands
    # Base and walls: the lowest band.
    assert set(terrain.face_colors[n_top:]) == {BANDS[0]["color"]}
    assert terrain.color == BANDS[0]["color"]
    # Band assignment is strict `<` on the cell's mean elevation.
    means = model.part("terrain").face_cell_mean_m[:n_top]
    idx = band_indices(means, [20.0, 40.0])
    expected = [BANDS[i]["color"] for i in idx]
    assert terrain.face_colors[:n_top] == expected
    assert parts["Water"][0].color == COLORS["water"]
    assert (
        colors_used(
            model, mode="elevation", colors=COLORS, bands=BANDS, include=include
        )
        == 4
    )


def test_band_indices_strict_less_than():
    assert list(
        band_indices(np.array([19.9, 20.0, 39.9, 40.0, 100.0]), [20.0, 40.0])
    ) == [0, 1, 1, 2, 2]


def test_viewer_payload_describes_every_part(built):
    _, _, model = built
    data = viewer_payload(model)
    assert data[:4] == MAGIC
    (n,) = struct.unpack("<I", data[4:8])
    header = json.loads(data[8 : 8 + n].rstrip(b"\0").decode("utf-8"))
    body = data[8 + n :]
    assert [p["key"] for p in header["parts"]] == [p.key for p in model.parts]
    for entry, part in zip(header["parts"], model.parts):
        pos = entry["positions"]
        arr = np.frombuffer(
            body[pos["offset"] : pos["offset"] + 12 * entry["nVertices"]], "<f4"
        )
        assert np.allclose(arr.reshape(-1, 3), part.mesh.vertices, atol=1e-3)
        assert entry["nFaces"] == len(part.mesh.faces)
    terrain = header["parts"][0]
    assert "cellMean" in terrain
    assert header["meta"]["size_mm"][0] == pytest.approx(TARGET_MM)
