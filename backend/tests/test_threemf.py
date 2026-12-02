"""Round-trip tests for the multi-part 3MF writer: named objects, the
palette verbatim, per-object default colors, optional per-face colors, and
exact vertex/triangle counts and coordinates (to 0.1 µm)."""

import numpy as np
import pytest
import trimesh

from core.threemf import ThreeMFObject, read_3mf, write_3mf

PALETTE = ["#1D4ED8", "#166534", "#78716C"]


def _boxes():
    a = trimesh.creation.box(extents=(10, 20, 3))
    a.apply_translation((5, 10, 1.5))
    b = trimesh.creation.box(extents=(4, 4, 8))
    b.apply_translation((2, 2, 4))
    return a, b


def test_roundtrip_names_colors_and_geometry():
    a, b = _boxes()
    face_colors = np.full(len(a.faces), -1, dtype=np.int64)
    face_colors[:4] = 2
    objects = [
        ThreeMFObject("Terrain", a.vertices, a.faces, 1, face_colors),
        ThreeMFObject("Buildings", b.vertices, b.faces, 0),
    ]
    data = write_3mf(objects, PALETTE, {"Title": "t & <test>"})
    parts = read_3mf(data)
    assert [p.name for p in parts] == ["Terrain", "Buildings"]
    assert parts[0].color == "#166534" and parts[1].color == "#1D4ED8"
    assert np.allclose(parts[0].vertices_mm, a.vertices, atol=1e-4)
    assert np.array_equal(parts[0].faces, a.faces)
    assert parts[0].face_colors[:4] == ["#78716C"] * 4
    assert parts[0].face_colors[4:] == ["#166534"] * (len(a.faces) - 4)
    assert parts[1].face_colors == ["#1D4ED8"] * len(b.faces)
    for p in parts:
        m = trimesh.Trimesh(p.vertices_mm, p.faces, process=False)
        assert m.is_watertight and m.volume > 0


def test_negative_and_tiny_coordinates_survive():
    v = np.array([[-1.23456, 0.00004, 123.45678], [0, 0, 0], [1, 0, 0], [0, 1, 0]])
    f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    parts = read_3mf(write_3mf([ThreeMFObject("x", v, f, 0)], ["#000000"]))
    assert np.allclose(parts[0].vertices_mm, np.round(v, 4), atol=1e-9)


def test_rejects_malformed_input():
    a, _ = _boxes()
    with pytest.raises(ValueError, match="hex"):
        write_3mf([ThreeMFObject("a", a.vertices, a.faces, 0)], ["blue"])
    with pytest.raises(ValueError, match="palette"):
        write_3mf([ThreeMFObject("a", a.vertices, a.faces, 3)], PALETTE)
    with pytest.raises(ValueError, match="one color per face"):
        write_3mf(
            [ThreeMFObject("a", a.vertices, a.faces, 0, np.zeros(3, dtype=int))],
            PALETTE,
        )
    with pytest.raises(ValueError, match="at least one part"):
        write_3mf([], PALETTE)
