"""Round-trip tests for the multi-part 3MF writer: named objects, the
palette verbatim, per-object default colors, optional per-face colors, and
exact vertex/triangle counts and coordinates (to 0.1 µm)."""

import io
import zipfile
from xml.etree import ElementTree

import numpy as np
import pytest
import trimesh

from core.threemf import CORE_NS, ThreeMFObject, read_3mf, write_3mf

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


def test_parts_are_one_assembled_object_named_for_bambu_studio():
    # F-54: one build item (an assembly of the parts as components), and
    # Bambu Studio's model_settings.config naming each part and giving it
    # the filament of its color. <object id> is the assembly's id, <part id>
    # a component's objectid (bbs_3mf.cpp, checked 2026-12-11).
    a, b = _boxes()
    objects = [
        ThreeMFObject("Terrain", a.vertices, a.faces, 1),
        ThreeMFObject("Water & Co", b.vertices, b.faces, 0),
    ]
    data = write_3mf(objects, PALETTE, name="Topo Maps model")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        model = ElementTree.fromstring(z.read("3D/3dmodel.model"))
        config = ElementTree.fromstring(z.read("Metadata/model_settings.config"))
        types = z.read("[Content_Types].xml").decode()
    ns = {"c": CORE_NS}
    items = model.findall("c:build/c:item", ns)
    assert len(items) == 1
    assembly = model.find(f"c:resources/c:object[@id='{items[0].get('objectid')}']", ns)
    assert assembly.get("name") == "Topo Maps model"
    component_ids = [c.get("objectid") for c in assembly.findall(".//c:component", ns)]
    assert component_ids == ["2", "3"]

    obj = config.find("object")
    assert obj.get("id") == assembly.get("id")
    assert obj.find("metadata[@key='name']").get("value") == "Topo Maps model"
    parts = obj.findall("part")
    assert [p.get("id") for p in parts] == component_ids
    assert [p.find("metadata[@key='name']").get("value") for p in parts] == [
        "Terrain",
        "Water & Co",
    ]
    assert [p.find("metadata[@key='extruder']").get("value") for p in parts] == [
        "2",
        "1",
    ]
    assert 'Extension="config"' in types
    # The parts still read back as meshes; the assembly is skipped.
    assert [p.name for p in read_3mf(data)] == ["Terrain", "Water & Co"]
