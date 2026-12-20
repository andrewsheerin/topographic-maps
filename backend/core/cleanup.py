"""Small-feature cleanup on the cell grid (F-73): green patches and inland
water bodies too small to print well go back to terrain before the parts
are built.

Everything here works on (H-1, W-1) boolean cell masks, the grid the parts
are assigned on, so every threshold is measured on the print. Three steps,
in this order, each off when its threshold is 0:
  thin   a piece narrower than the strip width is dropped only when it is
         also under the area minimum: a k x k opening finds the narrow
         parts, and the small ones among them go, so a barrier beach or a
         river corridor stays while a ragged edge or a short sliver goes;
  gaps   gaps narrower than the gap width between pieces are filled (a
         k x k closing; it erases nothing);
  small  8-connected pieces under the area minimum are dropped, except a
         piece that a named OSM feature touches, which stays at or above
         the printability floor (F-76: Touro Park prints on a Newport
         rectangle even though a lawn of its size would not).
Widths are whole cells, k = ceil(width_mm / cell_mm): a strip of k - 1
cells is narrower than the width and goes, one of k cells is at least the
width and stays. The square element is anchored on a cell corner, not a
cell centre, so k can be even (a 3 x 3 centred element could only remove
strips up to two cells wide).

The vertex side: the parts are carved and flattened per vertex and a cell
joins a part when any corner vertex is in it (D-8). `cells_touching` is
that rule; `vertices_inside` goes back, and for any mask that came out of
`cells_touching` the two are inverse, so cleaning the cells and carving the
vertices inside them prints exactly the cleaned cells."""

import numpy as np
from rasterio import features as rfeatures
from shapely.geometry import shape


def cells_touching(vertex_mask: np.ndarray) -> np.ndarray:
    """Vertex mask (H, W) -> the (H-1, W-1) cells with a corner in it."""
    m = vertex_mask
    return m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]


def vertices_inside(cell_mask: np.ndarray) -> np.ndarray:
    """Cell mask (H-1, W-1) -> the (H, W) vertices whose cells are all in
    it; a vertex on the grid's edge counts only the cells it has."""
    p = np.pad(cell_mask, 1, mode="edge")
    return p[:-1, :-1] & p[:-1, 1:] & p[1:, :-1] & p[1:, 1:]


def _integral(a: np.ndarray) -> np.ndarray:
    """Summed-area table: s[i, j] = sum of a[:i, :j]."""
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.int32)
    np.cumsum(np.cumsum(a, axis=0, dtype=np.int32), axis=1, out=s[1:, 1:])
    return s


def _window_sums(s: np.ndarray, k: int, rows: int, cols: int) -> np.ndarray:
    """Sum of every k x k window by its north-west corner, for the first
    `rows` x `cols` corners of the array `s` was built from."""
    return (
        s[k : k + rows, k : k + cols]
        - s[:rows, k : k + cols]
        - s[k : k + rows, :cols]
        + s[:rows, :cols]
    )


def open_square(mask: np.ndarray, k: int, outside: bool = False) -> np.ndarray:
    """Opening with a k x k square: the union of every k x k block of cells
    inside the mask, so anything narrower than k cells goes. `outside` is
    what cells past the grid's edge count as."""
    if k <= 1:
        return mask.copy()
    h, w = mask.shape
    p = k - 1
    padded = np.pad(mask, p, constant_values=outside)
    # Blocks that fit, by north-west corner, from p cells outside the grid.
    full = _window_sums(_integral(padded), k, h + p, w + p) == k * k
    # A cell is kept when any block containing it fits.
    return _window_sums(_integral(full), k, h, w) > 0


def close_square(mask: np.ndarray, k: int) -> np.ndarray:
    """Closing with a k x k square: gaps narrower than k cells are filled.
    Past the grid's edge counts as a gap's wall, so the edge is never a gap."""
    if k <= 1:
        return mask.copy()
    return ~open_square(~mask, k, outside=True)


def pieces(mask: np.ndarray) -> list[tuple[dict, float]]:
    """The 8-connected pieces of a cell mask, each as (GeoJSON geometry in
    cell coordinates, number of cells)."""
    if not mask.any():
        return []
    return [
        (geom, shape(geom).area)
        for geom, _ in rfeatures.shapes(
            mask.astype(np.uint8), mask=mask, connectivity=8
        )
    ]


def small_pieces(
    mask: np.ndarray,
    min_cells: float,
    floor_cells: float = 0.0,
    named: np.ndarray | None = None,
) -> np.ndarray:
    """The cells of the pieces of `mask` with fewer than `min_cells` cells.
    A piece with a cell in `named` is small only under `floor_cells`."""
    found = pieces(mask)
    if not found:
        return np.zeros_like(mask)
    labels = rfeatures.rasterize(
        [(geom, i + 1) for i, (geom, _) in enumerate(found)],
        out_shape=mask.shape,
        fill=0,
        dtype=np.int32,
    )
    n = np.array([count for _, count in found])
    small = n < min_cells
    if floor_cells > 0 and named is not None and named.any():
        has_name = np.bincount(labels[named & mask], minlength=len(found) + 1)[1:] > 0
        small &= ~(has_name & (n >= floor_cells))
    return np.isin(labels, np.nonzero(small)[0] + 1)


def clean_mask(
    mask: np.ndarray,
    min_cells: float,
    strip_k: int,
    gap_k: int,
    floor_cells: float = 0.0,
    named: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """The three steps above on one cell mask. `named` marks the cells a
    named feature covers; a piece touching one is kept at or above
    `floor_cells` (F-76). Returns the cleaned mask and
    `{"pieces": before, "pieces_kept": after}`."""
    out = mask.copy()
    stats = {"pieces": len(pieces(out))}
    if strip_k > 1 and min_cells > 0:
        thin = out & ~open_square(out, strip_k)
        out &= ~small_pieces(thin, min_cells)
    if gap_k > 1:
        out = close_square(out, gap_k)
    if min_cells > 0:
        out &= ~small_pieces(out, min_cells, floor_cells, named)
    stats["pieces_kept"] = len(pieces(out))
    return out, stats
