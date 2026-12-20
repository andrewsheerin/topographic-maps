"""Drawn rectangles (F-62, F-63): a rectangle drawn on the map prints as a
square-edged slab at its drawn extent.

A drawn rectangle is axis-aligned in latitude and longitude. On the UTM grid
that shape is a quadrilateral turned by the meridian convergence (about 0.8
degrees at Cape Cod) with slightly bowed sides, and the inscribed-rectangle
clip (F-35) would print less than was drawn. The print has to be a rectangle
on the grid, so the drawn shape is replaced by the axis-aligned UTM rectangle
through the midpoints of its four sides: each side keeps its length to within
cos(convergence), and every corner trades a sliver of ground in for an equal
sliver out (about (side / 2) x sin(convergence), 1 to 2 mm of print at Cape
Cod's scale). Everything downstream (the OSM query, the DEM mask, the clip)
treats that rectangle as the area, and the print scale comes from its extent,
so the long side is exact (F-37) and the edges are straight.

Ocean inside the rectangle (the Water layer's Fill / Cut away, F-63), applied
after the clip when the sea is on:
  fill  every ocean vertex (at or below sea level, or without data, which in
        the public tiles is open ocean) becomes the sea surface, so the slab
        is solid out to its edges;
  cut   the ocean that reaches the rectangle's edge is removed, so the print
        follows the coast; water at sea level that the rectangle encloses
        stays and prints as water. An optional rim (core.rim's band with the
        same smoothing as F-53) hugs the coast inside the rectangle.
Nodata as ocean and the enclosed-water rule are D-13 (PROPOSED)."""

from dataclasses import dataclass

import numpy as np
from pyproj import Transformer
from rasterio import features as rfeatures
from rasterio.transform import Affine
from shapely.geometry import Polygon, box, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.dem import inside_area
from core.geometry import utm_epsg_from_lon_lat
from core.rim import coastal_band

# Coordinates equal to this many degrees are the same corner (Leaflet writes
# a rectangle's repeated longitudes and latitudes bit for bit).
_SAME_DEG = 1e-9


@dataclass
class Rectangle:
    polygon_wgs84: Polygon  # the four UTM corners, as a WGS84 polygon
    box_utm: Polygon
    epsg: int


def is_latlon_rectangle(geom: BaseGeometry) -> bool:
    """A single ring of four corners on two longitudes and two latitudes:
    what the rectangle and square draw tools and the GPS square produce."""
    if geom.geom_type != "Polygon" or len(geom.interiors) > 0:
        return False
    corners = [
        (round(x / _SAME_DEG), round(y / _SAME_DEG))
        for x, y in geom.exterior.coords[:-1]
    ]
    if len(corners) != 4:
        return False
    xs = {x for x, _ in corners}
    ys = {y for _, y in corners}
    return (
        len(xs) == 2
        and len(ys) == 2
        and set(corners) == {(x, y) for x in xs for y in ys}
    )


def squared(geom_wgs84: Polygon) -> Rectangle:
    """The axis-aligned UTM rectangle through the midpoints of the drawn
    rectangle's four sides, and its WGS84 polygon."""
    lon, lat = geom_wgs84.centroid.coords[0]
    epsg = utm_epsg_from_lon_lat(lon, lat)
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True)
    ring = list(geom_wgs84.exterior.coords[:-1])
    mids = [
        to_utm.transform((x0 + x1) / 2, (y0 + y1) / 2)
        for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1])
    ]
    xs = [x for x, _ in mids]
    ys = [y for _, y in mids]
    rect = box(min(xs), min(ys), max(xs), max(ys))
    corners = [to_wgs.transform(x, y) for x, y in rect.exterior.coords[:-1]]
    return Rectangle(Polygon(corners), rect, epsg)


def present_cells(poly_utm: BaseGeometry, shape, transform: Affine) -> np.ndarray:
    """The (H-1, W-1) cells whose four vertices lie in the rectangle: the
    footprint that prints, whether or not the DEM has data there. Uses the
    grid's own rasterization (`dem.inside_area`) so it agrees with the DEM
    mask vertex for vertex."""
    v = inside_area(poly_utm, shape, transform)
    return v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]


def reaches_edge(mask: np.ndarray) -> np.ndarray:
    """The part of a bool mask connected (4-neighbour) to the array's edge."""
    reach = np.zeros_like(mask)
    reach[0, :], reach[-1, :], reach[:, 0], reach[:, -1] = (
        mask[0, :],
        mask[-1, :],
        mask[:, 0],
        mask[:, -1],
    )
    while True:
        grown = reach.copy()
        grown[1:, :] |= reach[:-1, :]
        grown[:-1, :] |= reach[1:, :]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= mask
        if np.array_equal(grown, reach):
            return reach
        reach = grown


def apply_ocean(
    dem: np.ndarray,
    transform: Affine,
    mode: str,
    sea_level_m: float,
    rim_m: float = 0.0,
) -> np.ndarray:
    """The ocean inside a clipped rectangle grid (every vertex is inside the
    rectangle). `fill`: ocean vertices become the sea surface. `cut`: the
    ocean that reaches the grid's edge is dropped (NaN), except a rim
    `rim_m` wide along the coast, which becomes the sea surface; enclosed
    ocean becomes the sea surface too. Returns the new grid; core.features
    then treats every vertex at or below sea level as sea."""
    sea_level = np.float32(sea_level_m)
    ocean = ~np.isfinite(dem) | (dem <= sea_level)
    out = dem.copy()
    if mode == "fill":
        out[ocean] = sea_level
        return out
    if mode != "cut":
        raise ValueError(f"Unknown ocean mode {mode!r}; use 'fill' or 'cut'.")
    cut = reaches_edge(ocean)
    out[ocean & ~cut] = sea_level
    out[cut] = np.nan
    if rim_m > 0 and cut.any() and not cut.all():
        body = ~cut  # what prints: land and the water it encloses
        pieces = rfeatures.shapes(body.astype(np.uint8), mask=body, transform=transform)
        band = coastal_band(unary_union([shape(g) for g, _ in pieces]), rim_m, None)
        rim = cut & inside_area(band, dem.shape, transform)
        out[rim] = sea_level
    return out
