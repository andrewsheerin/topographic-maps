"""Multi-part 3MF writer (and a reader for validation).

A 3MF file is a zip (OPC package) holding one XML model part. This writes it
directly, vectorized with numpy: trimesh's exporter can't name parts or
color them, and the format is simple. Each part is its own mesh <object>
with a name and a default color from one <m:colorgroup> palette (3MF
Materials & Properties extension); the terrain may additionally carry a
color per triangle (elevation bands). One assembly object holds the parts
as <components> and is the only build item, so every slicer loads one
object with several parts that stay in register.

Part names for Bambu Studio (F-54): Bambu names an object's parts from
Metadata/model_settings.config, its own project file, and showed the parts
of files without it unnamed (C-6). So the package also carries that file,
naming each part and giving it the filament (extruder) of its color. Checked against Bambu Studio's importer (bbs_3mf.cpp, 2026-12-11):
<object id> there matches the assembly's id, <part id> a component's
objectid. Other slicers ignore the file.

Coordinates are written in millimetres with 4 decimals (0.1 µm), well below
what a slicer resolves."""

import io
import re
import zipfile
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np

CORE_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
MATERIAL_NS = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"

CONTENT_TYPES_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="config" ContentType="application/xml"/>
</Types>
"""

RELS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_CHUNK = 250_000


@dataclass
class ThreeMFObject:
    name: str
    vertices_mm: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3) int
    color_index: int  # palette index for the whole part
    face_color_index: np.ndarray | None = None  # (m,) int, -1 = part default


def _xml_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _fixed4(values: np.ndarray) -> np.ndarray:
    """Floats -> bytes strings with exactly 4 decimals, vectorized: integer
    conversion is fast in numpy, per-element float formatting is not."""
    scaled = np.rint(np.asarray(values, dtype=np.float64) * 10000.0).astype(np.int64)
    neg = scaled < 0
    scaled = np.abs(scaled)
    whole = (scaled // 10000).astype("S")
    frac = np.char.zfill((scaled % 10000).astype("S"), 4)
    out = np.char.add(np.char.add(whole, b"."), frac)
    if neg.any():
        out = np.where(neg, np.char.add(b"-", out), out)
    return out


def _join(*cols) -> bytes:
    """Concatenate byte-string columns (constants or arrays) row-wise, with a
    newline after each row."""
    out = None
    for col in cols:
        piece = col if isinstance(col, np.ndarray) else np.asarray(col, dtype="S")
        out = piece if out is None else np.char.add(out, piece)
    out = np.char.add(out, b"\n")
    return b"".join(out.tolist()) if out.ndim else bytes(out) + b"\n"


def _vertex_block(v: np.ndarray, buf: io.BytesIO) -> None:
    for s in range(0, len(v), _CHUNK):
        chunk = v[s : s + _CHUNK]
        buf.write(
            _join(
                b'     <vertex x="',
                _fixed4(chunk[:, 0]),
                b'" y="',
                _fixed4(chunk[:, 1]),
                b'" z="',
                _fixed4(chunk[:, 2]),
                b'"/>',
            )
        )


def _triangle_block(f: np.ndarray, colors: np.ndarray | None, buf: io.BytesIO) -> None:
    for s in range(0, len(f), _CHUNK):
        chunk = f[s : s + _CHUNK].astype(np.int64)
        v1, v2, v3 = (chunk[:, k].astype("S") for k in range(3))
        if colors is None:
            buf.write(
                _join(b'     <triangle v1="', v1, b'" v2="', v2, b'" v3="', v3, b'"/>')
            )
            continue
        c = colors[s : s + _CHUNK].astype(np.int64)
        tail = np.where(
            c >= 0,
            np.char.add(np.char.add(b'" p1="', np.maximum(c, 0).astype("S")), b'"/>'),
            np.asarray(b'"/>', dtype="S"),
        )
        buf.write(_join(b'     <triangle v1="', v1, b'" v2="', v2, b'" v3="', v3, tail))


def model_settings_xml(
    assembly_id: int, name: str, parts: list[tuple[int, str, int]]
) -> bytes:
    """Bambu Studio's Metadata/model_settings.config for one assembly:
    `parts` is (component objectid, part name, extruder 1-based)."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<config>",
        f'  <object id="{assembly_id}">',
        f'    <metadata key="name" value="{_xml_escape(name)}"/>',
        f'    <metadata key="extruder" value="{parts[0][2]}"/>',
    ]
    for oid, part_name, extruder in parts:
        lines += [
            f'    <part id="{oid}" subtype="normal_part">',
            f'      <metadata key="name" value="{_xml_escape(part_name)}"/>',
            f'      <metadata key="extruder" value="{extruder}"/>',
            "    </part>",
        ]
    lines += ["  </object>", "</config>", ""]
    return "\n".join(lines).encode()


def write_3mf(
    objects: list[ThreeMFObject],
    palette: list[str],
    metadata: dict[str, str] | None = None,
    name: str = "Model",
) -> bytes:
    """Write a multi-part colored 3MF, the parts assembled as one object
    called `name`, and return its bytes. Fails loudly on malformed input
    rather than emitting a file a slicer will misread."""
    if not objects:
        raise ValueError("3MF export needs at least one part.")
    if not palette:
        raise ValueError("3MF export needs at least one palette color.")
    for c in palette:
        if not HEX_COLOR_RE.match(c):
            raise ValueError(f"Palette color {c!r} is not #RRGGBB hex.")
    for o in objects:
        if not (0 <= int(o.color_index) < len(palette)):
            raise ValueError(f"Part {o.name!r}: color index outside the palette.")
        if len(o.vertices_mm) == 0 or len(o.faces) == 0:
            raise ValueError(f"Part {o.name!r} is empty.")
        if o.faces.max() >= len(o.vertices_mm) or o.faces.min() < 0:
            raise ValueError(f"Part {o.name!r}: face indices outside its vertices.")
        if o.face_color_index is not None:
            if len(o.face_color_index) != len(o.faces):
                raise ValueError(f"Part {o.name!r}: one color per face is required.")
            if o.face_color_index.max() >= len(palette):
                raise ValueError(f"Part {o.name!r}: face color outside the palette.")

    buf = io.BytesIO()
    buf.write(
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<model unit="millimeter" xml:lang="en-US" xmlns="' + CORE_NS.encode() + b'" '
        b'xmlns:m="' + MATERIAL_NS.encode() + b'">\n'
    )
    for k, v in (metadata or {}).items():
        buf.write(
            f' <metadata name="{_xml_escape(k)}">{_xml_escape(str(v))}</metadata>\n'.encode()
        )
    buf.write(b' <resources>\n  <m:colorgroup id="1">\n')
    for c in palette:
        buf.write(f'   <m:color color="{c.upper()}"/>\n'.encode())
    buf.write(b"  </m:colorgroup>\n")

    object_ids = []
    for i, o in enumerate(objects):
        oid = 2 + i
        object_ids.append(oid)
        buf.write(
            f'  <object id="{oid}" type="model" name="{_xml_escape(o.name)}" '
            f'pid="1" pindex="{int(o.color_index)}">\n   <mesh>\n    <vertices>\n'.encode()
        )
        _vertex_block(np.asarray(o.vertices_mm, dtype=np.float64), buf)
        buf.write(b"    </vertices>\n    <triangles>\n")
        _triangle_block(np.asarray(o.faces), o.face_color_index, buf)
        buf.write(b"    </triangles>\n   </mesh>\n  </object>\n")

    assembly_id = 2 + len(objects)
    buf.write(
        f'  <object id="{assembly_id}" type="model" name="{_xml_escape(name)}">\n'
        "   <components>\n".encode()
    )
    for oid in object_ids:
        buf.write(f'    <component objectid="{oid}"/>\n'.encode())
    buf.write(b"   </components>\n  </object>\n")
    buf.write(b" </resources>\n <build>\n")
    buf.write(f'  <item objectid="{assembly_id}"/>\n'.encode())
    buf.write(b" </build>\n</model>\n")
    settings = model_settings_xml(
        assembly_id,
        name,
        [(oid, o.name, int(o.color_index) + 1) for oid, o in zip(object_ids, objects)],
    )

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
        z.writestr("_rels/.rels", RELS_XML)
        z.writestr("3D/3dmodel.model", buf.getvalue())
        z.writestr("Metadata/model_settings.config", settings)
    return out.getvalue()


@dataclass
class ThreeMFPart:
    name: str
    vertices_mm: np.ndarray
    faces: np.ndarray
    color: str | None
    face_colors: list[str | None]


def read_3mf(data: bytes) -> list[ThreeMFPart]:
    """Parse a 3MF written by this module (or any single-colorgroup 3MF) back
    into named parts with resolved colors, for validation."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ElementTree.fromstring(z.read("3D/3dmodel.model"))
    palette = [
        c.get("color")
        for c in root.findall(f".//{{{MATERIAL_NS}}}colorgroup/{{{MATERIAL_NS}}}color")
    ]
    parts = []
    for obj in root.findall(f".//{{{CORE_NS}}}resources/{{{CORE_NS}}}object"):
        if obj.find(f"{{{CORE_NS}}}mesh") is None:
            continue  # the assembly: components only
        verts = np.array(
            [
                [float(v.get("x")), float(v.get("y")), float(v.get("z"))]
                for v in obj.iter(f"{{{CORE_NS}}}vertex")
            ],
            dtype=np.float64,
        )
        tris = list(obj.iter(f"{{{CORE_NS}}}triangle"))
        faces = np.array(
            [[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))] for t in tris],
            dtype=np.int64,
        )
        pindex = obj.get("pindex")
        default = palette[int(pindex)] if pindex is not None and palette else None
        face_colors = [
            palette[int(t.get("p1"))] if t.get("p1") is not None else default
            for t in tris
        ]
        parts.append(
            ThreeMFPart(obj.get("name") or "", verts, faces, default, face_colors)
        )
    return parts
