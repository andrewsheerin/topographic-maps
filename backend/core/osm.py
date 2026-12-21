"""OpenStreetMap features via Overpass, in ONE request per generation:
roads, water (lakes + waterways), buildings and green space for the area.

Fetched in WGS84 (EPSG:4326); reprojection to UTM is explicit in
core.features. Responses are cached for a week (core.cache) so repeated runs
on the same area don't hit the public servers again.

Tag selections live in constants (water/waterway: user spec; green space:
Andrew's 2026-12-20 call, D-10, with woods as an option, F-72). Buildings:
`building=*` ways and multipolygon relations, height from `height`, then
`building:levels` x BUILDING_LEVEL_HEIGHT_M, then BUILDING_DEFAULT_HEIGHT_M
(D-9)."""

import json
import re
import time
from dataclasses import dataclass, field

import requests
from shapely.errors import GEOSException
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union
from shapely.validation import make_valid

import constants
from core.cache import cache_key, cached


@dataclass
class Building:
    geometry: BaseGeometry
    height_m: float
    height_source: str  # "height" | "levels" | "default"


@dataclass
class OsmFeatures:
    roads: list[tuple[str, LineString]] = field(default_factory=list)
    lakes: list[BaseGeometry] = field(default_factory=list)
    streams: list[tuple[str, LineString]] = field(default_factory=list)
    buildings: list[Building] = field(default_factory=list)
    parks: list[BaseGeometry] = field(default_factory=list)
    # The `name` tag of each lake and park, in the same order (None when
    # untagged): named features survive the small-feature cleanup at the
    # printability floor (F-76). Callers may leave these shorter than the
    # geometry lists; the rest count as unnamed.
    lake_names: list[str | None] = field(default_factory=list)
    park_names: list[str | None] = field(default_factory=list)


@dataclass
class OsmRequest:
    road_classes: tuple[str, ...] = ()
    lakes: bool = False
    streams: bool = False
    named_streams_only: bool = True
    buildings: bool = False
    parks: bool = False
    woods: bool = False  # with parks: landuse=forest and natural=wood too (F-72)

    @property
    def wants_anything(self) -> bool:
        return bool(
            self.road_classes
            or self.lakes
            or self.streams
            or self.buildings
            or self.parks
        )


# --- Overpass transport ---------------------------------------------------


def _post_overpass(
    query: str,
    *,
    timeout_s: int = constants.OVERPASS_HTTP_TIMEOUT_S,
    max_retries: int = 3,
) -> dict:
    """POST an Overpass query with retries and endpoint fallback.

    Overpass frequently returns 429/504 under load; those retry with
    exponential backoff (429 honours Retry-After, never faster than 10 s,
    F-26). Connection-level failures (dead DNS, refused, hang) mean the
    endpoint is down, not busy — fail fast to the next endpoint (F-24).
    Every endpoint's failure is reported. Returns parsed JSON on success."""
    errors: dict[str, Exception] = {}

    for endpoint in constants.OVERPASS_ENDPOINTS:
        for attempt in range(max_retries):
            try:
                r = requests.post(
                    endpoint,
                    data=query.encode("utf-8"),
                    headers={"User-Agent": constants.OVERPASS_USER_AGENT},
                    timeout=timeout_s,
                )
                r.raise_for_status()
                try:
                    return r.json()
                except ValueError as je:
                    raise RuntimeError(
                        f"Overpass returned non-JSON from {endpoint}. "
                        f"First 200 chars: {(r.text or '')[:200]}"
                    ) from je
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ) as e:
                errors[endpoint] = e
                break  # endpoint unreachable — try the next one immediately
            except Exception as e:
                errors[endpoint] = e
                if attempt < max_retries - 1:
                    delay = 2**attempt
                    resp = getattr(e, "response", None)
                    if resp is not None and resp.status_code == 429:
                        retry_after = resp.headers.get("Retry-After", "")
                        delay = max(
                            delay, int(retry_after) if retry_after.isdigit() else 10
                        )
                    time.sleep(delay)

    detail = " | ".join(f"{ep}: {err}" for ep, err in errors.items())
    raise RuntimeError(
        "OpenStreetMap (Overpass) failed on every server. This is usually "
        "temporary load; try again in a minute, or turn off roads, water, "
        f"buildings and parks to generate terrain only. Errors: {detail}"
    )


def overpass_poly_str(area_wgs84: BaseGeometry) -> str:
    """The `poly:` filter string. A MultiPolygon (multi-part coastal area,
    F-13) has no single exterior, so its convex hull is used — the query
    over-fetches across water and the results are clipped back to the true
    boundary later. Dense rings are thinned to keep the query cheap."""
    outer = area_wgs84 if area_wgs84.geom_type == "Polygon" else area_wgs84.convex_hull
    coords = list(outer.exterior.coords)
    if len(coords) > 300:
        step = max(1, len(coords) // 300)
        coords = coords[::step]
        if coords[0] != coords[-1]:
            coords.append(coords[0])
    return " ".join(f"{lat:.6f} {lon:.6f}" for lon, lat in coords)


def build_query(area_wgs84: BaseGeometry, want: OsmRequest) -> str:
    poly = f'(poly:"{overpass_poly_str(area_wgs84)}")'
    blocks = []
    if want.road_classes:
        hw = "|".join(want.road_classes)
        blocks.append(f'way["highway"~"^({hw})$"]{poly};')
    if want.lakes:
        water_re = "|".join(constants.WATER_POLYGON_VALUES)
        lu_re = "|".join(constants.RESERVOIR_LANDUSE_VALUES)
        for kind in ("way", "relation"):
            blocks.append(f'{kind}["natural"="water"]["water"~"^({water_re})$"]{poly};')
            blocks.append(f'{kind}["natural"="water"][!"water"]{poly};')
            blocks.append(f'{kind}["landuse"~"^({lu_re})$"]{poly};')
    if want.streams:
        ww = "|".join(constants.WATERWAY_VALUES)
        name_filter = '["name"]' if want.named_streams_only else ""
        blocks.append(f'way["waterway"~"^({ww})$"]{name_filter}{poly};')
    if want.buildings:
        blocks.append(f'way["building"]["building"!="no"]{poly};')
        blocks.append(f'relation["building"]["type"="multipolygon"]{poly};')
    if want.parks:
        for key, values in _green_tags(want.woods):
            vals = "|".join(values)
            blocks.append(f'way["{key}"~"^({vals})$"]{poly};')
            # Parks and protected areas are `type=boundary` relations as
            # often as multipolygons (the Cape Cod National Seashore, F-72).
            blocks.append(
                f'relation["{key}"~"^({vals})$"]'
                f'["type"~"^(multipolygon|boundary)$"]{poly};'
            )
    body = "\n  ".join(blocks)
    return (
        f"[out:json][timeout:{constants.OVERPASS_QUERY_TIMEOUT_S}];\n"
        f"(\n  {body}\n);\nout geom;\n"
    )


def fetch_osm(area_wgs84: BaseGeometry, want: OsmRequest) -> OsmFeatures:
    """Everything the requested layers need, in one Overpass call (cached)."""
    if not want.wants_anything:
        return OsmFeatures()
    query = build_query(area_wgs84, want)
    raw = cached(
        "osm",
        cache_key("osm", query),
        lambda: json.dumps(
            _post_overpass(query, timeout_s=constants.OVERPASS_HTTP_TIMEOUT_S)
        ).encode("utf-8"),
        ttl_s=constants.OSM_CACHE_TTL_S,
    )
    return parse_elements(json.loads(raw).get("elements", []), want)


# --- Parsing ---------------------------------------------------------------


def _way_polygon(el: dict) -> BaseGeometry | None:
    """A closed Overpass way with inline geometry -> Polygon (else None)."""
    pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
    if len(pts) < 4 or pts[0] != pts[-1]:
        return None
    poly = Polygon(pts)
    if poly.is_empty:
        return None
    return poly if poly.is_valid else poly.buffer(0)


def _rings_area(lines: list[LineString]) -> BaseGeometry:
    """The area enclosed by a set of ways: the lines noded where they cross
    (OSM rings can self-touch or cross; relation 19085227 on Cape Cod broke
    the union, F-71), polygonized, each piece made valid, then merged."""
    return unary_union([make_valid(p) for p in polygonize(unary_union(lines))])


def _relation_polygon(el: dict) -> BaseGeometry | None:
    """A multipolygon relation -> (Multi)Polygon: polygonize the outer member
    ways and subtract the inner ones (islands and courtyards stay out). A
    relation GEOS still can't resolve is dropped, with a line in the log,
    rather than failing the whole generation."""
    outers, inners = [], []
    for m in el.get("members", []):
        pts = [(p["lon"], p["lat"]) for p in m.get("geometry", [])]
        if len(pts) < 2:
            continue
        (inners if m.get("role") == "inner" else outers).append(LineString(pts))
    if not outers:
        return None
    try:
        outer = _rings_area(outers)
        if outer.is_empty:
            return None
        if inners:
            outer = outer.difference(_rings_area(inners))
    except GEOSException as e:
        print(f"OSM relation {el.get('id')} skipped: its rings are invalid ({e})")
        return None
    return None if outer.is_empty else outer


def _area_geometry(el: dict) -> BaseGeometry | None:
    return _relation_polygon(el) if el.get("type") == "relation" else _way_polygon(el)


_NUM_RE = re.compile(r"^\s*([0-9]+(?:[.,][0-9]+)?)\s*([a-zA-Z']*)\s*$")


def parse_height_m(tags: dict) -> tuple[float, str]:
    """Building height in metres and where it came from: the `height` tag
    (metres unless it says ft or '), else `building:levels` x
    BUILDING_LEVEL_HEIGHT_M, else BUILDING_DEFAULT_HEIGHT_M (D-9)."""
    h = tags.get("height")
    if h:
        m = _NUM_RE.match(str(h))
        if m:
            value = float(m.group(1).replace(",", "."))
            unit = m.group(2).lower()
            if unit in ("ft", "'", "feet"):
                value *= constants.FEET_TO_M
            if value > 0:
                return value, "height"
    levels = tags.get("building:levels")
    if levels:
        m = _NUM_RE.match(str(levels))
        if m:
            n = float(m.group(1).replace(",", "."))
            if n > 0:
                return n * constants.BUILDING_LEVEL_HEIGHT_M, "levels"
    return constants.BUILDING_DEFAULT_HEIGHT_M, "default"


def _is_still_water(tags: dict) -> bool:
    """A lake, pond or reservoir (F-22, F-55): natural=water with an allowed
    water=* value or none at all, or landuse=reservoir. Rivers, canals and
    other flowing water=* values stay out: one plane per polygon is wrong
    for water that runs downhill."""
    if tags.get("landuse") in constants.RESERVOIR_LANDUSE_VALUES:
        return True
    if tags.get("natural") != "water":
        return False
    return tags.get("water") in (None, *constants.WATER_POLYGON_VALUES)


def _green_tags(woods: bool) -> list[tuple[str, tuple[str, ...]]]:
    """The (key, values) pairs that count as green: the green-space set, and
    the woods set when the Woods checkbox is on (F-72)."""
    pairs = list(constants.GREEN_SPACE_TAGS.items())
    if woods:
        pairs += list(constants.WOODS_TAGS.items())
    return pairs


_PROTECT_CLASS_RE = re.compile(r"\s*(\d+)")


def _protects_nature(tags: dict) -> bool:
    """A feature whose `protect_class` says it protects something other than
    nature (a water supply, a fishery, a military or political interest) is
    never green, whatever else it is tagged (F-72). No class, or one that
    isn't a number, counts as nature."""
    m = _PROTECT_CLASS_RE.match(str(tags.get("protect_class", "")))
    return m is None or int(m.group(1)) <= constants.PROTECT_CLASS_NATURE_MAX


def _is_green(tags: dict, woods: bool = False) -> bool:
    if not _protects_nature(tags):
        return False
    return any(tags.get(key) in values for key, values in _green_tags(woods))


def parse_elements(elements: list[dict], want: OsmRequest) -> OsmFeatures:
    """Split the combined response by tags. An element can satisfy only one
    layer; the order below decides ties (a `building` tagged `leisure=park`
    is a building)."""
    out = OsmFeatures()
    for el in elements:
        tags = el.get("tags") or {}
        if not tags:
            continue
        hw = tags.get("highway")
        if want.road_classes and hw in want.road_classes and el.get("type") == "way":
            pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
            if len(pts) >= 2:
                out.roads.append((hw, LineString(pts)))
            continue
        ww = tags.get("waterway")
        if want.streams and ww in constants.WATERWAY_VALUES and el.get("type") == "way":
            pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
            if len(pts) >= 2:
                out.streams.append((ww, LineString(pts)))
            continue
        if want.lakes and _is_still_water(tags):
            geom = _area_geometry(el)
            if geom is not None:
                out.lakes.append(geom)
                out.lake_names.append(tags.get("name") or None)
            continue
        if want.buildings and tags.get("building") and tags.get("building") != "no":
            geom = _area_geometry(el)
            if geom is not None:
                height_m, source = parse_height_m(tags)
                out.buildings.append(Building(geom, height_m, source))
            continue
        if want.parks and _is_green(tags, want.woods):
            geom = _area_geometry(el)
            if geom is not None:
                out.parks.append(geom)
                out.park_names.append(tags.get("name") or None)
    return out
