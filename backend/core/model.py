"""The generated model: named printable parts in millimetres, plus the
exports (STL, colored 3MF) and the metadata the viewer shows.

Vertical placement (F-37 lesson: exact dimensions): x = col * cell_mm, y
north-up, z = (elevation - lowest elevation) * z_scale * mm_per_m + base.
The lowest point of the carved terrain sits exactly `base_mm` above the
plate; the model's footprint is exactly the grid's extent."""

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import trimesh

import constants
from core.dem import Grid
from core.features import FeatureGrid
from core.solids import CLASS_KEYS, build_solid, check_solid
from core.stl import write_stl
from core.threemf import ThreeMFObject, write_3mf

METERS_TO_MM = constants.METERS_TO_MM

PART_NAMES = {
    "terrain": "Terrain",
    "water": "Water",
    "roads": "Roads",
    "parks": "Parks",
    "buildings": "Buildings",
}
PART_ORDER = ("terrain", "water", "roads", "parks", "buildings")


@dataclass
class Part:
    key: str
    name: str
    mesh: trimesh.Trimesh
    n_top_faces: int
    # Terrain only: elevation (m) of the cell each top vertex is the
    # north-west corner of (0 elsewhere), and per top face — both for banding.
    cell_mean_m: np.ndarray | None = None
    face_cell_mean_m: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "faces": int(len(self.mesh.faces)),
            "vertices": int(len(self.mesh.vertices)),
            "volume_mm3": float(self.mesh.volume),
            **self.info,
        }


@dataclass
class Model:
    parts: list[Part]
    size_mm: tuple[float, float, float]
    mm_per_m: float
    z_scale: float
    z0_m: float
    base_mm: float
    cell_mm: float
    grid_shape: tuple[int, int]
    elevation_min_m: float
    elevation_max_m: float
    dataset: str
    attribution: list[str]
    counts: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    created: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    # The cell grid the parts were built from (not in the summary): which
    # part each cell joined, which cells print, and the building index per
    # cell. For pictures and checks (scripts/parts_picture.py).
    cell_class: np.ndarray | None = None
    cell_ok: np.ndarray | None = None
    building_cells: np.ndarray | None = None

    def part(self, key: str) -> Part | None:
        return next((p for p in self.parts if p.key == key), None)

    def elevation_to_mm(self, z_m: float) -> float:
        return (z_m - self.z0_m) * self.z_scale * self.mm_per_m + self.base_mm

    def summary(self) -> dict:
        return {
            "size_mm": [round(v, 4) for v in self.size_mm],
            "mm_per_m": self.mm_per_m,
            "scale_denominator": round(1.0 / (self.mm_per_m / METERS_TO_MM)),
            "z_scale": self.z_scale,
            "z0_m": self.z0_m,
            "base_mm": self.base_mm,
            "cell_mm": self.cell_mm,
            "grid_shape": list(self.grid_shape),
            "elevation_min_m": self.elevation_min_m,
            "elevation_max_m": self.elevation_max_m,
            "dataset": self.dataset,
            "attribution": self.attribution,
            "parts": [p.summary() for p in self.parts],
            "triangles": int(sum(len(p.mesh.faces) for p in self.parts)),
            "counts": self.counts,
            "timings": self.timings,
            "settings": self.settings,
            "created": self.created,
        }


def build_model(
    grid: Grid,
    fg: FeatureGrid,
    *,
    scale_xy: float,
    z_scale: float,
    base_mm: float,
    buildings: dict | None,
    dataset: str,
    settings: dict,
    progress=None,
) -> Model:
    """Solids for the terrain and every present feature, in print mm."""
    H, W = grid.dem.shape
    mm_per_m = scale_xy * METERS_TO_MM
    cell_mm = grid.px_m * mm_per_m
    base_mm = float(base_mm)
    if base_mm <= 0:
        raise ValueError("Base thickness must be > 0 mm to form a printable solid.")
    z_exag = float(z_scale)
    if z_exag <= 0:
        z_exag = 1.0
    z_exag = min(z_exag, constants.Z_EXAG_MAX)

    finite = np.isfinite(fg.z_carved)
    if not finite.any():
        raise RuntimeError("DEM contains no finite elevation samples after clipping.")
    z0 = float(np.nanmin(fg.z_carved))
    zmax = float(np.nanmax(fg.z_flat))
    if zmax - z0 > constants.RELIEF_SANITY_MAX_M:
        raise RuntimeError(
            f"DEM relief looks unrealistic ({zmax - z0:.1f} m). "
            "This usually indicates a bad DEM or unit mismatch."
        )

    def to_mm(z_m: np.ndarray) -> np.ndarray:
        out = (z_m - z0) * z_exag * mm_per_m + base_mm
        return np.where(np.isfinite(out), out, 0.0)

    x_mm = np.arange(W, dtype=np.float64) * cell_mm
    y_mm = (H - 1 - np.arange(H, dtype=np.float64)) * cell_mm
    top_terrain = to_mm(fg.z_carved)
    top_flat = to_mm(fg.z_flat)
    plate = np.zeros((H, W), dtype=np.float64)

    if not fg.cell_ok.any():
        raise RuntimeError(
            "No complete grid cells inside the area — the area is too small for "
            "this DEM resolution; reduce downsample or pick a larger area."
        )

    parts: list[Part] = []

    # Terrain: carved top, flat base on the plate.
    if progress:
        progress("mesh", 0.0, "Building the terrain")
    terrain_cells = np.where(fg.cell_ok, 0, -1).astype(np.int32)
    solid = build_solid(terrain_cells, x_mm, y_mm, top_v=top_terrain, bot_v=plate)
    check_solid(solid.mesh, "terrain")
    cell_mean = np.zeros((H, W), dtype=np.float32)
    cm = (
        fg.z_flat[:-1, :-1]
        + fg.z_flat[:-1, 1:]
        + fg.z_flat[1:, :-1]
        + fg.z_flat[1:, 1:]
    ) / 4.0
    cm = np.where(fg.cell_ok, cm, 0.0)
    cell_mean[:-1, :-1] = cm
    n_top_v = len(solid.top_rows)
    per_vertex = np.zeros(len(solid.mesh.vertices), dtype=np.float32)
    per_vertex[:n_top_v] = cell_mean[solid.top_rows, solid.top_cols]
    ci, cj = solid.cells
    per_cell = cm[ci, cj].astype(np.float32)
    parts.append(
        Part(
            "terrain",
            PART_NAMES["terrain"],
            solid.mesh,
            solid.n_top_faces,
            cell_mean_m=per_vertex,
            face_cell_mean_m=np.concatenate([per_cell, per_cell]),
        )
    )

    # Feature parts fill their recess: top = the flattened, uncarved surface;
    # bottom = the carved terrain, embedded PART_EMBED_MM (D-7).
    class_of = {key: cls_id for cls_id, key in CLASS_KEYS.items()}
    for key in ("water", "roads", "parks"):
        cells = fg.cell_class == class_of[key]
        if not cells.any():
            continue
        if progress:
            progress("mesh", 0.4, f"Building the {key} part")
        cell_id = np.where(cells, 0, -1).astype(np.int32)
        solid = build_solid(
            cell_id,
            x_mm,
            y_mm,
            top_v=top_flat,
            bot_v=top_terrain - constants.PART_EMBED_MM,
        )
        check_solid(solid.mesh, key)
        parts.append(Part(key, PART_NAMES[key], solid.mesh, solid.n_top_faces))

    # Buildings: flat roofs above the mean ground, floors just under the
    # lowest ground corner (D-9).
    if buildings and fg.buildings:
        if progress:
            progress("mesh", 0.7, "Building the buildings")
        n = len(fg.buildings)
        height_scale = float(buildings.get("height_scale") or 1.0)
        min_height_mm = float(buildings.get("min_height_mm") or 0.0)
        roof = np.empty(n, dtype=np.float64)
        floor = np.empty(n, dtype=np.float64)
        for k, b in enumerate(fg.buildings):
            h_mm = max(b.height_m * z_exag * height_scale * mm_per_m, min_height_mm)
            ground_mm = (b.ground_mean_m - z0) * z_exag * mm_per_m + base_mm
            roof[k] = ground_mm + h_mm
            floor[k] = (b.ground_min_m - z0) * z_exag * mm_per_m + base_mm
            floor[k] -= constants.PART_EMBED_MM
        idx = np.maximum(fg.building_cells, 0)
        top_c = roof[idx]
        bot_c = floor[idx]
        solid = build_solid(fg.building_cells, x_mm, y_mm, top_c=top_c, bot_c=bot_c)
        check_solid(solid.mesh, "buildings")
        sources = {}
        for b in fg.buildings:
            sources[b.height_source] = sources.get(b.height_source, 0) + 1
        parts.append(
            Part(
                "buildings",
                PART_NAMES["buildings"],
                solid.mesh,
                solid.n_top_faces,
                info={"count": n, "height_sources": sources},
            )
        )

    size_x = float(x_mm.max() - x_mm.min())
    size_y = float(y_mm.max() - y_mm.min())
    size_z = float(max(p.mesh.vertices[:, 2].max() for p in parts))
    # The terrain's XY extent is the printed footprint: it always spans the
    # whole (clipped) grid, since the grid is cropped to the area.
    tv = parts[0].mesh.vertices
    size_x = float(tv[:, 0].max() - tv[:, 0].min())
    size_y = float(tv[:, 1].max() - tv[:, 1].min())

    attribution = [
        constants.ATTRIBUTION_DEM.get(
            dataset, f"Elevation: {dataset} via OpenTopography"
        )
    ]
    if any(p.key != "terrain" for p in parts):
        attribution.append(constants.ATTRIBUTION_OSM)

    return Model(
        parts=parts,
        size_mm=(size_x, size_y, size_z),
        mm_per_m=mm_per_m,
        z_scale=z_exag,
        z0_m=z0,
        base_mm=base_mm,
        cell_mm=cell_mm,
        grid_shape=(H, W),
        # The terrain's own range (before recesses), for legends and bands.
        elevation_min_m=float(np.nanmin(fg.z_flat)),
        elevation_max_m=zmax,
        dataset=dataset,
        attribution=attribution,
        counts=dict(fg.counts),
        settings=settings,
        cell_class=fg.cell_class,
        cell_ok=fg.cell_ok,
        building_cells=fg.building_cells,
    )


# --- Coloring and export ---------------------------------------------------------


def band_indices(values_m: np.ndarray, cutoffs_m: list[float]) -> np.ndarray:
    """Band per value: the first band whose cutoff exceeds the value (strict
    `<`, as the original treeline/snowline behaved); the last band is
    unbounded. `cutoffs_m` has one entry per band except the last."""
    return np.searchsorted(
        np.asarray(cutoffs_m, dtype=np.float64), values_m, side="right"
    )


def _sorted_bands(bands: list[dict]) -> tuple[list[float], list[str]]:
    """Bands sorted by cutoff; only the highest may omit `upto_m`."""
    bands = sorted(bands, key=lambda b: (b["upto_m"] is None, b["upto_m"] or 0.0))
    cutoffs = [b["upto_m"] for b in bands[:-1]]
    if any(c is None for c in cutoffs):
        raise ValueError(
            "Only the highest color band may leave its 'up to' elevation empty."
        )
    return [float(c) for c in cutoffs], [b["color"].upper() for b in bands]


def export_stl_bytes(model: Model, include: list[str]) -> bytes:
    """One binary STL of the included parts (default: terrain + buildings,
    the single-material print: water and roads are the recesses)."""
    parts = [p for p in model.parts if p.key in include]
    if not parts:
        raise ValueError("Nothing to export: no part selected.")
    if len(parts) == 1:
        mesh = parts[0].mesh
    else:
        mesh = trimesh.util.concatenate([p.mesh for p in parts])
    header = "Topo Maps | " + " | ".join(model.attribution)
    return write_stl(mesh.vertices, mesh.faces, header)


def export_3mf_bytes(
    model: Model,
    *,
    mode: str,
    colors: dict[str, str],
    bands: list[dict] | None,
    include: list[str],
) -> bytes:
    """Named, colored parts. In `feature` mode every part is one color; in
    `elevation` mode the terrain's top faces take their band's color and its
    base and walls the lowest band (F-32), other parts keep their colors."""
    parts = [p for p in model.parts if p.key in include]
    if not parts:
        raise ValueError("Nothing to export: no part selected.")
    palette: list[str] = []

    def color_index(hex_color: str) -> int:
        hex_color = hex_color.upper()
        if hex_color not in palette:
            palette.append(hex_color)
        return palette.index(hex_color)

    objects = []
    for p in parts:
        face_colors = None
        if p.key == "terrain" and mode == "elevation":
            if not bands:
                raise ValueError("Elevation coloring needs at least one band.")
            cutoffs, band_colors = _sorted_bands(bands)
            band_idx = [color_index(c) for c in band_colors]
            default = band_idx[0]
            fc = np.full(len(p.mesh.faces), -1, dtype=np.int64)
            top = band_indices(p.face_cell_mean_m, cutoffs)
            fc[: p.n_top_faces] = np.asarray(band_idx, dtype=np.int64)[top]
            face_colors = fc
        else:
            default = color_index(colors[p.key])
        objects.append(
            ThreeMFObject(
                name=p.name,
                vertices_mm=p.mesh.vertices,
                faces=p.mesh.faces,
                color_index=default,
                face_color_index=face_colors,
            )
        )
    metadata = {
        "Title": "Topo Maps terrain model",
        "Application": "Topo Maps",
        "Description": "; ".join(model.attribution),
        "CreationDate": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    return write_3mf(objects, palette, metadata, name="Topo Maps model")


def colors_used(
    model: Model, *, mode: str, colors: dict[str, str], bands, include
) -> int:
    """Distinct colors in the export: the AMS slot count."""
    used = set()
    for p in model.parts:
        if p.key not in include:
            continue
        if p.key == "terrain" and mode == "elevation":
            used.update(b["color"].upper() for b in (bands or []))
        else:
            used.add(colors[p.key].upper())
    return len(used)
