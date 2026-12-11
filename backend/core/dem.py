"""DEM acquisition and preparation: download from OpenTopography (cached),
then entirely in memory: crop to the area, reproject to its UTM zone at the
working resolution, mask outside the area. No intermediate files.

CRS handling is explicit throughout (science-integrity: CRS is never assumed,
nodata is never silently filled). Nodata becomes NaN before any resampling,
so averaging can't smear a sentinel value into valid cells (closes F-30)."""

import math
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.warp
import requests
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from shapely.geometry.base import BaseGeometry

import config
import constants
from core.cache import cache_key, cached
from core.geometry import utm_epsg_from_lon_lat


@dataclass
class Grid:
    """A working DEM: metres, NaN outside the area or where the source has
    no data. `transform` maps (col, row) pixel corners to UTM metres; the
    mesh treats pixel centres as vertices. `px_m` is the square cell size."""

    dem: np.ndarray  # (H, W) float32, metres
    transform: Affine
    px_m: float
    epsg: int
    poly_utm: BaseGeometry


def normalize_dataset(name: str) -> str:
    if not name:
        return constants.DEFAULT_DATASET
    name = str(name).strip()
    if name not in constants.DATASET_ALIASES:
        raise RuntimeError(
            f"Unknown DEM dataset {name!r}. "
            f"Choose one of: {', '.join(constants.DATASET_ALIASES)}."
        )
    return constants.DATASET_ALIASES[name]


def _request_dem(dataset: str, w: float, s: float, e: float, n: float) -> bytes:
    api_key = config.require_opentopo_api_key()
    if dataset in constants.USGSDEM_DATASETS:
        url = "https://portal.opentopography.org/API/usgsdem"
        params = dict(datasetName=dataset)
    else:
        url = "https://portal.opentopography.org/API/globaldem"
        params = dict(demtype=dataset)
    params.update(
        west=w, south=s, east=e, north=n, outputFormat="GTiff", API_Key=api_key
    )
    r = requests.get(url, params=params, timeout=180)
    if not r.ok:
        raise RuntimeError(
            f"OpenTopography request failed (HTTP {r.status_code}) for "
            f"dataset {dataset!r}: {r.text.strip()[:300]}"
        )
    return r.content


def tile_names(naming: str, bounds: tuple[float, float, float, float]) -> list[str]:
    """The 1° x 1° tiles covering WGS84 bounds (w, s, e, n). `usgs` names a
    tile by its north-west corner (n42w072 spans 41–42 N, 72–71 W);
    `copernicus` by its south-west corner (N41_00_W072_00)."""
    w, s, e, n = bounds
    names = []
    for lat0 in range(math.floor(s), math.ceil(n)):
        for lon0 in range(math.floor(w), math.ceil(e)):
            if naming == "usgs":
                top = lat0 + 1
                ns = f"n{top:02d}" if top > 0 else f"s{-top:02d}"
                ew = f"w{-lon0:03d}" if lon0 < 0 else f"e{lon0:03d}"
                names.append(ns + ew)
            elif naming == "copernicus":
                ns = f"N{lat0:02d}" if lat0 >= 0 else f"S{-lat0:02d}"
                ew = f"W{-lon0:03d}" if lon0 < 0 else f"E{lon0:03d}"
                names.append(f"{ns}_00_{ew}_00")
            else:
                raise ValueError(f"Unknown tile naming {naming!r}")
    return names


_GDAL_HTTP_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    VSI_CACHE="TRUE",
)


def _fetch_direct(dataset: str, bounds: tuple[float, float, float, float]) -> bytes:
    """Window-read the public COG tiles covering `bounds` and return one
    GeoTIFF (bytes) in the tiles' own CRS. Tiles that don't exist (open
    ocean) are skipped; no tile at all is an error."""
    from rasterio.errors import RasterioIOError
    from rasterio.merge import merge

    src = constants.DIRECT_DEM_SOURCES[dataset]
    urls = [src["url"].format(tile=t) for t in tile_names(src["naming"], bounds)]
    with rasterio.Env(**_GDAL_HTTP_ENV):
        datasets = []
        try:
            for url in urls:
                try:
                    datasets.append(rasterio.open(url))
                except RasterioIOError:
                    continue
            if not datasets:
                raise RuntimeError(
                    f"No {dataset} tile covers this area ({', '.join(urls)}). "
                    "The dataset may not cover it; try another elevation source."
                )
            mosaic, transform = merge(
                datasets, bounds=bounds, nodata=datasets[0].nodata
            )
            profile = datasets[0].profile.copy()
        finally:
            for ds in datasets:
                ds.close()
    profile.update(
        driver="GTiff",
        height=mosaic.shape[1],
        width=mosaic.shape[2],
        transform=transform,
        count=1,
        compress="deflate",
        tiled=False,
    )
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(mosaic[0], 1)
        return mem.read()


def fetch_dem(dataset: str, bounds_wgs84: tuple[float, float, float, float]) -> bytes:
    """GeoTIFF bytes for the WGS84 bounds (w, s, e, n), padded by
    DEM_FETCH_MARGIN_DEG, from the disk cache when the same request was made
    before (DEMs are static, so the cache never expires). `_aws` datasets are
    read from public tiles without a key; the rest from OpenTopography."""
    dataset = normalize_dataset(dataset)
    m = constants.DEM_FETCH_MARGIN_DEG
    w, s, e, n = bounds_wgs84
    box = (round(w - m, 6), round(s - m, 6), round(e + m, 6), round(n + m, 6))
    key = cache_key("dem", dataset, box)
    if dataset in constants.DIRECT_DEM_SOURCES:
        return cached("dem", key, lambda: _fetch_direct(dataset, box), ttl_s=None)
    return cached("dem", key, lambda: _request_dem(dataset, *box), ttl_s=None)


def inside_area(geom: BaseGeometry, shape, transform: Affine) -> np.ndarray:
    """Vertices (pixel centres) inside `geom`, a UTM polygon. The one
    rasterization the grid mask and the ocean rim share, so they agree
    vertex for vertex. Empty geometry: nothing inside."""
    if geom.is_empty:
        return np.zeros(shape, dtype=bool)
    return geometry_mask([geom], out_shape=shape, transform=transform, invert=True)


def prepare_grid(
    polygon_wgs84: BaseGeometry,
    dem_bytes: bytes,
    downsample: int = 1,
    upsample: int = 1,
    extra_utm: BaseGeometry | None = None,
) -> Grid:
    """Downloaded GeoTIFF -> working grid in the area's UTM zone.

    One warp does reprojection and resampling together: the native UTM cell
    size times `downsample` / `upsample`. Coarsening averages source cells
    (nodata excluded, as NaN); refining is bilinear, which invents no terrain
    information and only buys placement resolution for features (F-28 W-1).
    Cells outside the area polygon are NaN, except inside `extra_utm` (the
    ocean rim's band, in the area's UTM CRS), which keeps its elevations
    for core.rim to decide."""
    lon, lat = polygon_wgs84.centroid.coords[0]
    epsg = utm_epsg_from_lon_lat(lon, lat)
    dst_crs = CRS.from_epsg(epsg)

    with MemoryFile(dem_bytes) as mem, mem.open() as src:
        src_crs = src.crs
        if src_crs is None:
            raise RuntimeError("The downloaded DEM has no CRS; refusing to guess.")
        # Crop to the area's bounds in the source CRS (plus one pixel).
        poly_src = (
            gpd.GeoSeries([polygon_wgs84], crs="EPSG:4326").to_crs(src_crs).iloc[0]
        )
        if extra_utm is not None and not extra_utm.is_empty:
            extra_src = gpd.GeoSeries([extra_utm], crs=epsg).to_crs(src_crs).iloc[0]
            poly_src = poly_src.union(extra_src)
        window = (
            rasterio.windows.from_bounds(*poly_src.bounds, transform=src.transform)
            .round_offsets()
            .round_lengths()
        )
        window = rasterio.windows.Window(
            max(0, window.col_off - 1),
            max(0, window.row_off - 1),
            min(src.width - max(0, window.col_off - 1), window.width + 2),
            min(src.height - max(0, window.row_off - 1), window.height + 2),
        )
        data = src.read(1, window=window).astype(np.float32)
        src_transform = src.window_transform(window)
        nodata = src.nodata

    if nodata is not None and np.isfinite(nodata):
        data[data == np.float32(nodata)] = np.nan
    data[~np.isfinite(data)] = np.nan
    if not np.isfinite(data).any():
        raise RuntimeError(
            "The DEM has no valid elevation inside this area. The dataset may "
            "not cover it; try another dataset."
        )

    # Native UTM grid for this extent, then scale it to the working
    # resolution. Square cells (calculate_default_transform guarantees it).
    h, w = data.shape
    src_bounds = rasterio.transform.array_bounds(h, w, src_transform)
    t_native, w_native, h_native = rasterio.warp.calculate_default_transform(
        src_crs, dst_crs, w, h, *src_bounds
    )
    px_native = abs(t_native.a)
    factor = max(1, int(downsample)) / max(1, int(upsample))
    px_m = px_native * factor
    w_dst = max(2, math.ceil(w_native / factor))
    h_dst = max(2, math.ceil(h_native / factor))
    transform = Affine(px_m, 0.0, t_native.c, 0.0, -px_m, t_native.f)

    dst = np.full((h_dst, w_dst), np.nan, dtype=np.float32)
    rasterio.warp.reproject(
        data,
        dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.average if factor > 1 else Resampling.bilinear,
    )

    poly_utm = gpd.GeoSeries([polygon_wgs84], crs="EPSG:4326").to_crs(epsg).iloc[0]
    # buffer(0) adds no margin (F-18) — it only normalizes any invalidity
    # introduced by reprojection.
    poly_utm = poly_utm.buffer(0.0)
    keep = poly_utm if extra_utm is None else poly_utm.union(extra_utm)
    dst[~inside_area(keep, dst.shape, transform)] = np.nan

    if not np.isfinite(dst).any():
        raise RuntimeError(
            "No elevation samples fall inside the area at this resolution; "
            "the area is too small for the dataset, or lies outside its coverage."
        )
    return Grid(
        dem=dst, transform=transform, px_m=float(px_m), epsg=epsg, poly_utm=poly_utm
    )
