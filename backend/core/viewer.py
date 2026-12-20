"""The binary payload the in-app 3D viewer loads: every part's positions and
indices, plus the terrain's per-vertex cell elevation for banding.

Layout: b"TOPO" | uint32 header length | header JSON (padded to 4 bytes) |
buffers. The header lists each part with byte offsets into the buffers.
Little-endian float32 positions (mm) and uint32 indices. One request, no
parsing beyond JSON on the client."""

import json
import struct

import numpy as np

from core.model import Model

MAGIC = b"TOPO"


def _pad4(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


def viewer_payload(model: Model) -> bytes:
    buffers: list[bytes] = []
    offset = 0

    def put(arr: np.ndarray) -> dict:
        nonlocal offset
        raw = _pad4(np.ascontiguousarray(arr).tobytes())
        entry = {"offset": offset, "length": len(raw)}
        buffers.append(raw)
        offset += len(raw)
        return entry

    parts = []
    for p in model.parts:
        entry = {
            "key": p.key,
            "name": p.name,
            "nVertices": int(len(p.mesh.vertices)),
            "nFaces": int(len(p.mesh.faces)),
            "nTopFaces": int(p.n_top_faces),
            "positions": put(p.mesh.vertices.astype("<f4")),
            "indices": put(p.mesh.faces.astype("<u4")),
        }
        if p.cell_mean_m is not None:
            entry["cellMean"] = put(p.cell_mean_m.astype("<f4"))
        parts.append(entry)

    header = json.dumps({"version": 1, "parts": parts, "meta": model.summary()}).encode(
        "utf-8"
    )
    header = _pad4(header)
    return MAGIC + struct.pack("<I", len(header)) + header + b"".join(buffers)
