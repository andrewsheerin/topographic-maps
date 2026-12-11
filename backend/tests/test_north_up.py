"""North up (F-56): every output puts geographic north along +Y, the back of
the print bed, so a hanging loop added at the top in CAD lands on the
north edge. Checked from a WGS84 GeoTIFF whose ground rises to the north
and east, through the grid, the model, the STL, the 3MF and the viewer
payload. North is the UTM grid's north, within the meridian convergence of
true north (about 1.5 degrees at Newport, RI)."""

import json
import struct

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from core.dem import prepare_grid
from core.features import build_feature_grid
from core.model import build_model, export_3mf_bytes, export_stl_bytes
from core.osm import OsmFeatures
from core.pipeline import clip_and_scale
from core.solids import cell_ok_mask
from core.stl import read_stl
from core.threemf import read_3mf
from core.viewer import MAGIC, viewer_payload

COLORS = dict.fromkeys(["terrain", "water", "roads", "parks", "buildings"], "#808080")


def _rising_north_east_tiff() -> bytes:
    """1 arc-second WGS84 raster near Newport: 0 m at the south-west corner,
    100 m higher at the north edge and 10 m higher at the east edge."""
    n = 300
    rows, cols = np.mgrid[0:n, 0:n].astype(np.float32)
    data = (n - 1 - rows) * (100.0 / (n - 1)) + cols * (10.0 / (n - 1))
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


def _model():
    area = box(-71.38, 41.48, -71.34, 41.53)  # taller than wide
    grid = prepare_grid(area, _rising_north_east_tiff())
    dem, transform, scale_xy = clip_and_scale(
        grid.dem, grid.transform, grid.px_m, 120.0, False, None, None
    )
    grid.dem, grid.transform = dem, transform
    cell_ok = cell_ok_mask(dem)
    fg = build_feature_grid(
        grid, OsmFeatures(), scale_xy, 1.0, None, None, None, None, cell_ok
    )
    return build_model(
        grid,
        fg,
        scale_xy=scale_xy,
        z_scale=1.0,
        base_mm=2.0,
        buildings=None,
        dataset="USGS10m",
        settings={},
    )


def _assert_north_is_plus_y(vertices: np.ndarray) -> None:
    top = vertices[vertices[:, 2] > 2.0 + 1e-6]  # the surface, not the base
    y, z = top[:, 1], top[:, 2]
    x = top[:, 0]
    # Higher to the north (+Y) and, more weakly, to the east (+X).
    assert np.corrcoef(y, z)[0, 1] > 0.95
    assert np.corrcoef(x, z)[0, 1] > 0.0
    north = y > np.percentile(y, 90)
    south = y < np.percentile(y, 10)
    assert z[north].mean() > z[south].mean() + 1.0


def test_model_is_north_up_and_taller_than_wide():
    model = _model()
    assert model.size_mm[1] > model.size_mm[0]  # the area is taller than wide
    _assert_north_is_plus_y(model.parts[0].mesh.vertices)


def test_every_export_is_north_up():
    model = _model()
    stl = read_stl(export_stl_bytes(model, ["terrain"]))
    _assert_north_is_plus_y(stl.vertices)
    parts = read_3mf(
        export_3mf_bytes(
            model, mode="feature", colors=COLORS, bands=None, include=["terrain"]
        )
    )
    _assert_north_is_plus_y(parts[0].vertices_mm)
    # The viewer draws the payload's positions as given: z up, +Y the back
    # of the bed (its FRONT marker sits at -Y).
    payload = viewer_payload(model)
    assert payload[: len(MAGIC)] == MAGIC
    (hlen,) = struct.unpack_from("<I", payload, len(MAGIC))
    header = json.loads(payload[len(MAGIC) + 4 : len(MAGIC) + 4 + hlen])
    base = len(MAGIC) + 4 + hlen
    entry = header["parts"][0]["positions"]
    start = base + entry["offset"]
    pos = np.frombuffer(payload[start : start + entry["length"]], dtype="<f4")
    _assert_north_is_plus_y(pos.reshape(-1, 3)[: header["parts"][0]["nVertices"]])
