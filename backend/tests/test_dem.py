"""DEM preparation without the network: tile naming for the keyless sources,
and the in-memory warp (crop, reproject, resample, mask) on a synthetic
GeoTIFF — including the F-30 case, where averaging must never mix a nodata
sentinel into valid cells."""

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from core.dem import normalize_dataset, prepare_grid, tile_names


def test_tile_names_newport_and_edges():
    newport = (-71.364, 41.448, -71.284, 41.523)
    assert tile_names("usgs", newport) == ["n42w072"]
    assert tile_names("copernicus", newport) == ["N41_00_W072_00"]
    # Crossing a tile edge needs both tiles.
    assert tile_names("usgs", (-72.1, 41.5, -71.9, 41.6)) == ["n42w073", "n42w072"]
    # Southern and eastern hemispheres.
    assert tile_names("usgs", (170.2, -14.4, 170.3, -14.3)) == ["s14e170"]
    # Copernicus names by the south-west corner: the tile spanning 15–14 S is S15.
    assert tile_names("copernicus", (170.2, -14.4, 170.3, -14.3)) == ["S15_00_E170_00"]
    assert tile_names("copernicus", (8.4, 47.3, 8.6, 47.4)) == ["N47_00_E008_00"]


def test_normalize_dataset_rejects_unknown():
    assert normalize_dataset("COP30_aws") == "COP30_aws"
    with pytest.raises(RuntimeError, match="Unknown DEM dataset"):
        normalize_dataset("SRTM15")


def _geotiff(data, nodata, origin=(-71.40, 41.55), px=1 / 3600):
    """A WGS84 GeoTIFF in memory: 1 arc-second pixels from `origin` (lon, lat)."""
    transform = from_origin(origin[0], origin[1], px, px)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
            nodata=nodata,
        ) as dst:
            dst.write(data.astype(np.float32), 1)
        return mem.read()


def test_prepare_grid_reprojects_to_utm_and_masks_outside():
    data = np.full((400, 400), 25.0, dtype=np.float32)
    area = box(-71.38, 41.47, -71.32, 41.52)  # inside the raster
    grid = prepare_grid(area, _geotiff(data, -9999.0))
    assert grid.epsg == 32619
    assert 25.0 < grid.px_m < 35.0  # ~1 arc-second in metres at 41.5 N
    assert grid.transform.a == pytest.approx(grid.px_m)
    assert grid.transform.e == pytest.approx(-grid.px_m)
    inside = np.isfinite(grid.dem)
    assert inside.any() and not inside.all()  # masked outside the area
    assert np.allclose(grid.dem[inside], 25.0, atol=1e-3)
    assert rasterio.crs.CRS.from_epsg(grid.epsg).is_projected


def test_prepare_grid_never_smears_nodata_when_averaging():
    # F-30: a -9999 nodata block next to 100 m land. With downsample=2 the
    # average must come from land cells only — never a value pulled toward
    # -9999, and never a fake "valid" number inside the nodata block.
    data = np.full((400, 400), 100.0, dtype=np.float32)
    data[:, :200] = -9999.0
    area = box(-71.38, 41.47, -71.32, 41.52)
    grid = prepare_grid(area, _geotiff(data, -9999.0), downsample=2)
    valid = grid.dem[np.isfinite(grid.dem)]
    assert valid.size > 0
    assert valid.min() >= 99.0 and valid.max() <= 101.0
    assert np.isnan(grid.dem).any()  # the nodata side stays nodata


def test_prepare_grid_upsample_is_bilinear_and_keeps_range():
    rng = np.random.default_rng(1)
    data = rng.uniform(10.0, 90.0, size=(300, 300)).astype(np.float32)
    area = box(-71.38, 41.49, -71.34, 41.52)
    g1 = prepare_grid(area, _geotiff(data, -9999.0))
    g2 = prepare_grid(area, _geotiff(data, -9999.0), upsample=2)
    assert g2.px_m == pytest.approx(g1.px_m / 2)
    assert g2.dem.shape[0] >= 2 * g1.dem.shape[0] - 2
    assert np.nanmin(g2.dem) >= 10.0 - 1e-3 and np.nanmax(g2.dem) <= 90.0 + 1e-3


def test_prepare_grid_rejects_area_without_data():
    data = np.full((100, 100), -9999.0, dtype=np.float32)
    area = box(-71.39, 41.53, -71.38, 41.54)
    with pytest.raises(RuntimeError, match="no valid elevation"):
        prepare_grid(area, _geotiff(data, -9999.0))
