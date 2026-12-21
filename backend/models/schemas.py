"""Pydantic request models — the API boundary. All values are print-mm or
metres as named; see `.claude/rules/science-integrity.md` (units are
explicit). Defaults mirror `constants.py`, which names each value's source."""

from typing import Any, Literal

from pydantic import BaseModel, Field

import constants

_HEX = r"^#[0-9A-Fa-f]{6}$"


# --- Layers ------------------------------------------------------------------


class RoadEtch(BaseModel):
    width_mm: float = Field(ge=0)
    depth_mm: float = Field(ge=0)


def _default_etch() -> dict[str, RoadEtch]:
    return {
        k: RoadEtch(width_mm=w, depth_mm=constants.ROAD_DEPTH_MM)
        for k, w in constants.ROAD_WIDTHS_MM.items()
    }


class RoadsLayer(BaseModel):
    """OSM `highway` classes to carve (and print as the Roads part), with
    per-class print width and depth (D-1). Widths below the renderable floor
    are clamped up by the backend (F-28 W-5)."""

    enabled: bool = False
    classes: list[str] = Field(default_factory=lambda: list(constants.ROAD_WIDTHS_MM))
    etch: dict[str, RoadEtch] = Field(default_factory=_default_etch)


class StreamWidths(BaseModel):
    river: float = constants.STREAM_WIDTHS_MM["river"]
    stream: float = constants.STREAM_WIDTHS_MM["stream"]
    brook: float = constants.STREAM_WIDTHS_MM["brook"]


class WaterLayer(BaseModel):
    """Sea (by elevation, F-33), lakes (each flattened to its own plane,
    F-22), streams (V-profile carve, F-28) and the ocean rim around the
    coastal edges (F-53), all one Water part. `ocean` applies to a drawn
    rectangle with the sea on (F-63): `fill` prints every ocean cell as flat
    water out to the edges (a solid slab); `cut` leaves the ocean unprinted
    so the print follows the coast, with the rim as an option inside the
    rectangle."""

    enabled: bool = False
    sea: bool = True
    ocean: Literal["fill", "cut"] = "fill"
    lakes: bool = True
    streams: bool = True
    named_only: bool = True  # F-31: only waterways with a `name` tag
    sea_level_m: float = constants.SEA_LEVEL_MAX_M
    rim: bool = True
    rim_mm: float = Field(default=constants.RIM_WIDTH_MM, ge=0)
    recess_mm: float = Field(default=constants.WATER_RECESS_MM, ge=0)
    stream_widths_mm: StreamWidths = StreamWidths()
    stream_depth_mm: float = Field(default=constants.STREAM_DEPTH_MM, ge=0)


class BuildingsLayer(BaseModel):
    """OSM building footprints as flat-roofed prisms on the terrain (D-9)."""

    enabled: bool = False
    height_scale: float = Field(default=1.0, gt=0)  # on top of the terrain's z_scale
    min_footprint_mm2: float = Field(default=constants.BUILDING_MIN_FOOTPRINT_MM2, ge=0)
    min_height_mm: float = Field(default=0.0, ge=0)  # 0 = true scaled height


class ParksLayer(BaseModel):
    """Green space (constants.GREEN_SPACE_TAGS) recessed and filled flush;
    `woods` adds constants.WOODS_TAGS, off by default (F-72)."""

    enabled: bool = False
    woods: bool = False
    recess_mm: float = Field(default=constants.PARK_RECESS_MM, ge=0)


class Cleanup(BaseModel):
    """Small features that don't print well go back to terrain (F-73), in
    print mm: green patches under `min_patch_mm2` and inland water bodies
    under `min_pond_mm2`; a piece narrower than `min_strip_mm` when it is
    also under its area minimum; gaps under `fill_gap_mm` between green
    patches are filled. 0 turns a filter off. With `keep_named`, a piece a
    named OSM feature touches stays at or above the printability floor
    (three extrusion lines square, a 2 x 2 block of cells) whatever the
    minimums say (F-76). The UI sends its Auto values, computed from the
    print size (settings.js); these defaults are the printability floors."""

    min_patch_mm2: float = Field(default=constants.CLEANUP_AREA_FLOOR_MM2, ge=0)
    min_pond_mm2: float = Field(default=constants.CLEANUP_AREA_FLOOR_MM2, ge=0)
    min_strip_mm: float = Field(default=constants.CLEANUP_STRIP_MM, ge=0)
    fill_gap_mm: float = Field(default=constants.CLEANUP_GAP_MM, ge=0)
    keep_named: bool = True


class Layers(BaseModel):
    water: WaterLayer = WaterLayer()
    roads: RoadsLayer = RoadsLayer()
    buildings: BuildingsLayer = BuildingsLayer()
    parks: ParksLayer = ParksLayer()
    cleanup: Cleanup = Cleanup()


# --- Size and resolution -----------------------------------------------------------


class Sizing(BaseModel):
    target_max_mm: float = Field(default=200.0, gt=0)
    z_scale: float = Field(default=2.0, gt=0)
    base_thickness_mm: float = Field(default=2.0, gt=0)  # print mm (F-17)
    # F-35: clip the terrain to the largest axis-aligned rectangle inside its
    # footprint before meshing — straight edges instead of the stair-stepped
    # reprojection margin. F-36: exact print dimensions for that clip (both
    # or neither; equal = square); they then govern the scale.
    clean_edges: bool = False
    clip_width_mm: float | None = Field(default=None, gt=0)
    clip_height_mm: float | None = Field(default=None, gt=0)


class Resolution(BaseModel):
    """Coarsen (average) or refine (bilinear, F-28 W-1) the working grid.
    The UI's auto mode lands cells near one extrusion width (F-34); the
    backend never resamples silently."""

    downsample: int = Field(default=1, ge=1, le=20)
    upsample: int = Field(default=1, ge=1, le=4)


class GenerateRequest(BaseModel):
    area: dict[str, Any]  # GeoJSON Feature or geometry, WGS84
    dem_dataset: str = constants.DEFAULT_DATASET
    resolution: Resolution = Resolution()
    sizing: Sizing = Sizing()
    layers: Layers = Layers()


# --- Export ----------------------------------------------------------------------


class ElevationBand(BaseModel):
    """One color band (F-32): cells with mean elevation below `upto_m`
    (strict); the highest band omits upto_m and takes everything above."""

    upto_m: float | None = None
    color: str = Field(pattern=_HEX)


class PartColors(BaseModel):
    terrain: str = Field(pattern=_HEX)
    water: str = Field(pattern=_HEX)
    roads: str = Field(pattern=_HEX)
    parks: str = Field(pattern=_HEX)
    buildings: str = Field(pattern=_HEX)


class ExportRequest(BaseModel):
    """What to write from a finished job. The STL is the single-material
    print (terrain + buildings by default); the 3MF carries every included
    part named and colored, by feature or by elevation band."""

    format: Literal["3mf", "stl"]
    mode: Literal["feature", "elevation"] = "feature"
    colors: PartColors
    bands: list[ElevationBand] = Field(default_factory=list, max_length=16)
    include: list[str] = Field(
        default_factory=lambda: ["terrain", "water", "roads", "parks", "buildings"]
    )


# --- Places ----------------------------------------------------------------------


class BBox(BaseModel):
    """Geographic extent in WGS84 decimal degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float


class PlaceSummary(BaseModel):
    """One TIGER county subdivision (town/city) in the picker list.
    `area_km2` is the approximate bbox area, display-only."""

    geoid: str
    name: str
    state: str
    county: str | None = None
    bbox: BBox
    area_km2: float


class PlaceDetail(PlaceSummary):
    geometry: dict[str, Any]  # GeoJSON polygon, WGS84
