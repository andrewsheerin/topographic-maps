"""Watertight solids from grid cells, and the clean-edge clip.

Everything printable is a "heightfield solid": a set of grid cells, a top
surface, a bottom surface and vertical walls where the set ends. The terrain
is one (top = carved DEM, bottom = the flat base); each feature part is one
(top = the uncarved surface it fills to, bottom = the carved terrain, slightly
embedded); buildings are many at once (per-building flat roof and floor).

Units: vertices in print millimetres, x east, y north, z up, z = 0 on the
build plate."""

from dataclasses import dataclass

import numpy as np
import trimesh

# Cell classes for the feature parts (also their priority: higher wins a
# cell that touches several features, constants.PART_PRIORITY).
LAND, PARKS, WATER, ROADS = 0, 1, 2, 3
CLASS_KEYS = {PARKS: "parks", WATER: "water", ROADS: "roads"}


# --- Cell masks -------------------------------------------------------------


def erode_nodata_pinches(cell_ok: np.ndarray) -> np.ndarray:
    """Drop one cell of every diagonally-touching pair (F-20).

    Two cells sharing only a corner put two boundary loops through the same
    vertex; sealing then gives that corner's vertical wall edge four incident
    faces — non-manifold. Eroding one cell (one DEM pixel, invisible at print
    scale) restores manifoldness. Iterates because a removal can expose a new
    diagonal pair; strictly monotone, so it terminates."""
    cell_ok = cell_ok.copy()
    while True:
        nw_se = (
            cell_ok[:-1, :-1] & cell_ok[1:, 1:] & ~cell_ok[:-1, 1:] & ~cell_ok[1:, :-1]
        )
        ne_sw = (
            cell_ok[:-1, 1:] & cell_ok[1:, :-1] & ~cell_ok[:-1, :-1] & ~cell_ok[1:, 1:]
        )
        if not (nw_se.any() or ne_sw.any()):
            return cell_ok
        drop = np.zeros_like(cell_ok)
        drop[1:, 1:] |= nw_se  # drop the south-east cell of a NW/SE pair
        drop[1:, :-1] |= ne_sw  # drop the south-west cell of a NE/SW pair
        cell_ok &= ~drop


def cell_ok_mask(dem: np.ndarray) -> np.ndarray:
    """The (H-1, W-1) mask of grid cells that become faces: all four corners
    finite (F-19), diagonal pinches eroded (F-20)."""
    finite = np.isfinite(dem)
    cell_ok = finite[:-1, :-1] & finite[:-1, 1:] & finite[1:, :-1] & finite[1:, 1:]
    return erode_nodata_pinches(cell_ok)


def _pinches(mask: np.ndarray):
    """Checkerboard corners of a bool mask: arrays of (i, j) where cells
    (i, j) & (i+1, j+1) are in and the other two out (nw_se), and where
    (i, j+1) & (i+1, j) are in and the other two out (ne_sw)."""
    nw_se = mask[:-1, :-1] & mask[1:, 1:] & ~mask[:-1, 1:] & ~mask[1:, :-1]
    ne_sw = mask[:-1, 1:] & mask[1:, :-1] & ~mask[:-1, :-1] & ~mask[1:, 1:]
    return np.argwhere(nw_se), np.argwhere(ne_sw)


def resolve_part_pinches(
    cell_class: np.ndarray, cell_ok: np.ndarray | None = None
) -> np.ndarray:
    """Make every feature class pinch-free, highest priority first.

    A class's diagonal pair is joined by converting one of the two
    off-diagonal cells when it belongs to a lower class and is printable
    (`cell_ok`): the feature grows by one cell, so thin lines stay connected.
    When neither off-diagonal cell can take it, one cell of the pair is
    dropped to land instead, and that cell may not rejoin the class: without
    that rule a dropped cell could be the only way to join another pinch,
    grow back, and loop forever. Each cell then changes at most twice per
    class (joins, then is dropped), so the loop ends; the round limit only
    guards that invariant."""
    cls = cell_class.copy()
    printable = np.ones(cls.shape, dtype=bool) if cell_ok is None else cell_ok
    for k in sorted(CLASS_KEYS, reverse=True):
        dropped = np.zeros(cls.shape, dtype=bool)
        for _ in range(2 * cls.size + 1):
            mask = cls == k
            nw_se, ne_sw = _pinches(mask)
            if len(nw_se) == 0 and len(ne_sw) == 0:
                break
            for cands, erode in [
                *(([(i, j + 1), (i + 1, j)], (i + 1, j + 1)) for i, j in nw_se),
                *(([(i, j), (i + 1, j + 1)], (i + 1, j)) for i, j in ne_sw),
            ]:
                lower = [
                    c for c in cands if cls[c] < k and printable[c] and not dropped[c]
                ]
                if lower:
                    # Prefer the lowest class (land before parks).
                    target = min(lower, key=lambda c: cls[c])
                    cls[target] = k
                elif cls[erode] == k:
                    cls[erode] = LAND
                    dropped[erode] = True
        else:
            raise RuntimeError(
                "Could not make the feature parts manifold; this is a bug — "
                "please report the area and settings."
            )
    return cls


def erode_id_pinches(cell_id: np.ndarray) -> np.ndarray:
    """For many bodies at once (buildings): wherever two cells of the same
    id touch only at a corner, drop the south-east / south-west one.
    Monotone, so it terminates."""
    ids = cell_id.copy()
    while True:
        same_nw_se = (ids[:-1, :-1] == ids[1:, 1:]) & (ids[:-1, :-1] >= 0)
        pinch1 = (
            same_nw_se
            & (ids[:-1, 1:] != ids[:-1, :-1])
            & (ids[1:, :-1] != ids[:-1, :-1])
        )
        same_ne_sw = (ids[:-1, 1:] == ids[1:, :-1]) & (ids[:-1, 1:] >= 0)
        pinch2 = (
            same_ne_sw & (ids[:-1, :-1] != ids[:-1, 1:]) & (ids[1:, 1:] != ids[:-1, 1:])
        )
        if not (pinch1.any() or pinch2.any()):
            return ids
        drop = np.zeros_like(ids, dtype=bool)
        drop[1:, 1:] |= pinch1
        drop[1:, :-1] |= pinch2
        ids[drop] = -1


# --- The solid builder -------------------------------------------------------


def build_solid(
    cell_id: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    top_v: np.ndarray | None = None,
    bot_v: np.ndarray | None = None,
    top_c: np.ndarray | None = None,
    bot_c: np.ndarray | None = None,
) -> "Solid":
    """A watertight solid over the cells where `cell_id >= 0`.

    Cells with the same id share vertices; different ids are separate bodies
    (each gets its own vertex copies and its own walls, so two buildings
    that touch stay two closed shells). Top and bottom heights come either
    per vertex (`top_v`/`bot_v`, shape (H, W)) or per cell (`top_c`/`bot_c`,
    shape (H-1, W-1), constant over a body). `x_mm` (W,) and `y_mm` (H,)
    position the grid vertices.

    Faces are ordered [top, bottom, walls] and the top faces of cell (i, j)
    are the two triangles whose third vertex is the cell's north-west corner
    — one vertex per cell, which lets a per-cell attribute ride on the
    vertices (the viewer's banding)."""
    H1, W1 = cell_id.shape
    H, W = H1 + 1, W1 + 1
    ci, cj = np.nonzero(cell_id >= 0)
    if ci.size == 0:
        raise RuntimeError("No grid cells to build a solid from.")
    ids = cell_id[ci, cj].astype(np.int64)
    n_cells = ci.size

    # Corner order: tl, tr, bl, br (row-major in the raster; north-west first).
    rows = np.stack([ci, ci, ci + 1, ci + 1], axis=1)
    cols = np.stack([cj, cj + 1, cj, cj + 1], axis=1)
    keys = ids[:, None] * (H * W) + rows * W + cols
    uniq, first, inv = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    inv = inv.reshape(n_cells, 4)
    n = len(uniq)
    r = (uniq % (H * W)) // W
    c = uniq % W

    if top_c is not None:
        zt = np.repeat(top_c[ci, cj][:, None], 4, axis=1)
    else:
        zt = top_v[rows, cols]
    if bot_c is not None:
        zb = np.repeat(bot_c[ci, cj][:, None], 4, axis=1)
    else:
        zb = bot_v[rows, cols]
    zt_u = zt.ravel()[first]
    zb_u = zb.ravel()[first]

    vertices = np.empty((2 * n, 3), dtype=np.float64)
    vertices[:n, 0] = x_mm[c]
    vertices[:n, 1] = y_mm[r]
    vertices[:n, 2] = zt_u
    vertices[n:, 0] = x_mm[c]
    vertices[n:, 1] = y_mm[r]
    vertices[n:, 2] = zb_u

    tl, tr, bl, br = inv[:, 0], inv[:, 1], inv[:, 2], inv[:, 3]
    # Counter-clockwise from above (x east, y north): both triangles end on
    # the north-west corner (the provoking vertex for flat shading).
    top = np.concatenate([np.column_stack([bl, br, tl]), np.column_stack([br, tr, tl])])
    bottom = top[:, ::-1] + n

    # Walls where a cell's neighbour across an edge is a different id (or
    # outside). Edges in the top surface's CCW order: south bl->br, east
    # br->tr, north tr->tl, west tl->bl. For a CCW top edge a->b the outward
    # wall is (a, b_bottom, b) + (a, a_bottom, b_bottom).
    pad = np.full((H1 + 2, W1 + 2), -1, dtype=np.int64)
    pad[1:-1, 1:-1] = cell_id
    south = pad[ci + 2, cj + 1] != ids
    east = pad[ci + 1, cj + 2] != ids
    north = pad[ci, cj + 1] != ids
    west = pad[ci + 1, cj] != ids
    walls = []
    for a, b, on in ((bl, br, south), (br, tr, east), (tr, tl, north), (tl, bl, west)):
        a, b = a[on], b[on]
        walls.append(np.column_stack([a, b + n, b]))
        walls.append(np.column_stack([a, a + n, b + n]))

    faces = np.concatenate([top, bottom, *walls]).astype(np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return Solid(
        mesh=mesh, n_top_faces=len(top), top_rows=r, top_cols=c, cells=(ci, cj)
    )


@dataclass
class Solid:
    """A built solid plus the bookkeeping the viewer and the colored export
    need: which grid vertex each top vertex is (`top_rows`/`top_cols`, the
    first `len(top_rows)` mesh vertices), and the cells in face order (the
    top faces are [tri 1 of every cell, tri 2 of every cell])."""

    mesh: trimesh.Trimesh
    n_top_faces: int
    top_rows: np.ndarray
    top_cols: np.ndarray
    cells: tuple[np.ndarray, np.ndarray]


def check_solid(mesh: trimesh.Trimesh, what: str) -> None:
    """Refuse to go on with a mesh a slicer would misread."""
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError(
            f"The {what} mesh is not watertight — refusing to export a broken "
            "model. This is a bug; please report the area and settings."
        )
    if mesh.volume <= 0:
        raise RuntimeError(f"The {what} mesh has non-positive volume (inverted).")


# --- Clean-edge clip (F-35 / F-36) ----------------------------------------------


def largest_true_rect(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Inclusive (r0, r1, c0, c1) bounds of the largest all-True axis-aligned
    rectangle in a 2D bool mask (F-35). Histogram-of-heights with a monotonic
    stack, O(h·w)."""
    h, w = mask.shape
    heights = np.zeros(w, dtype=np.int64)
    best_area = 0
    best = None
    for r in range(h):
        heights = np.where(mask[r], heights + 1, 0)
        stack = []  # (start_col, height), heights strictly increasing
        for c in range(w + 1):
            cur = int(heights[c]) if c < w else 0
            start = c
            while stack and stack[-1][1] >= cur:
                s, ht = stack.pop()
                if ht * (c - s) > best_area:
                    best_area = ht * (c - s)
                    best = (r - ht + 1, r, s, c - 1)
                start = s
            if cur > 0 and (not stack or stack[-1][1] < cur):
                stack.append((start, cur))
    if best is None:
        raise RuntimeError(
            "No solid rectangle fits inside the terrain footprint — "
            "the area is too small or fragmented for the clean-edge clip."
        )
    return best


def largest_true_rect_with_aspect(
    mask: np.ndarray, aspect_wh: float
) -> tuple[int, int, int, int]:
    """Inclusive (r0, r1, c0, c1) bounds of the largest rectangle of the
    given width:height ratio that fits entirely in a 2D bool mask (F-36).
    Cells are square in UTM, so a cell-aspect of 1.0 is an exactly square
    print. Among all positions of the maximal size, the one closest to the
    footprint centroid wins. Binary search on height; each candidate size is
    checked everywhere at once with a summed-area table."""
    h, w = mask.shape
    counts = np.zeros((h + 1, w + 1), dtype=np.int64)
    np.cumsum(np.cumsum(mask, axis=0), axis=1, out=counts[1:, 1:])

    def positions(hc, wc):
        if hc > h or wc > w:
            return None
        window = (
            counts[hc : h + 1, wc : w + 1]
            - counts[0 : h - hc + 1, wc : w + 1]
            - counts[hc : h + 1, 0 : w - wc + 1]
            + counts[0 : h - hc + 1, 0 : w - wc + 1]
        )
        hit = window == hc * wc
        return hit if hit.any() else None

    def size_for(hc):
        return hc, max(1, int(round(hc * aspect_wh)))

    lo, hi, best_hc = 0, h, 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if positions(*size_for(mid)) is not None:
            best_hc = mid
            lo = mid
        else:
            hi = mid - 1
    if best_hc == 0:
        raise RuntimeError(
            "No rectangle of the requested shape fits inside the terrain "
            "footprint — the area is too small or fragmented for this clip."
        )

    hc, wc = size_for(best_hc)
    hits = positions(hc, wc)
    rows, cols = np.nonzero(hits)
    true_r, true_c = np.nonzero(mask)
    cr, cc = true_r.mean(), true_c.mean()
    d2 = (rows + hc / 2 - cr) ** 2 + (cols + wc / 2 - cc) ** 2
    k = int(np.argmin(d2))
    r0, c0 = int(rows[k]), int(cols[k])
    return r0, r0 + hc - 1, c0, c0 + wc - 1
