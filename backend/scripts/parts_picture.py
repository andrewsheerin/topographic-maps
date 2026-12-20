"""A top-down picture of the parts a request prints, one pixel per grid
cell (or `--cell N` pixels), in the print's colours: land gray, water blue,
roads and buildings white, parks green (Andrew's filaments, F-58); cells
that don't print are transparent. North is up.

Run from the repo root with a GenerateRequest JSON (what the UI posts to
/api/generate; `frontend/src/lib/settings.js` builds one):
    .venv/Scripts/python.exe backend/scripts/parts_picture.py request.json out.png [--cell 2]
The request runs through the normal pipeline (cached inputs when it ran
before); the picture comes from the model's cell classes, so it shows
exactly what the parts cover."""

import json
import os
import struct
import sys
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from core import pipeline  # noqa: E402
from core.solids import LAND, PARKS, ROADS, WATER  # noqa: E402
from models.schemas import GenerateRequest  # noqa: E402

COLORS = {
    LAND: (0x7F, 0x7E, 0x83),
    WATER: (0x00, 0x14, 0x89),
    ROADS: (0xFF, 0xFF, 0xFF),
    PARKS: (0x03, 0x46, 0x38),
}
BUILDING = (0xFF, 0xFF, 0xFF)


def write_png(path: str, rgba: np.ndarray) -> None:
    """Write an (H, W, 4) uint8 array as a PNG; stdlib only."""
    h, w = rgba.shape[:2]
    raw = b"".join(b"\x00" + rgba[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def picture(model, cell_px: int = 1) -> np.ndarray:
    cls, ok = model.cell_class, model.cell_ok
    rgba = np.zeros((*cls.shape, 4), dtype=np.uint8)
    for value, color in COLORS.items():
        rgba[(cls == value) & ok] = (*color, 255)
    if model.building_cells is not None:
        rgba[(model.building_cells >= 0) & ok] = (*BUILDING, 255)
    return np.repeat(np.repeat(rgba, cell_px, axis=0), cell_px, axis=1)


def main(request_path: str, out_path: str, cell_px: int = 1) -> None:
    with open(request_path, encoding="utf-8") as f:
        req = GenerateRequest(**json.load(f))
    model = pipeline.generate(req, lambda s, f, d: print(f"  {s:<9} {f:4.0%}  {d}"))
    write_png(out_path, picture(model, cell_px))
    sx, sy, sz = model.size_mm
    print(
        f"{out_path}: {model.cell_class.shape[1]} x {model.cell_class.shape[0]} cells, print {sx:.1f} x {sy:.1f} x {sz:.1f} mm"
    )


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cell = int(sys.argv[sys.argv.index("--cell") + 1]) if "--cell" in sys.argv else 1
    main(args[0], args[1], cell)
