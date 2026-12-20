"""Binary STL writer with an attribution header, and a reader for validation."""

import io

import numpy as np
import trimesh

_RECORD = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("v3", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)


def write_stl(vertices_mm: np.ndarray, faces: np.ndarray, header: str = "") -> bytes:
    """Binary STL of one mesh. `header` (ASCII, <= 80 bytes) carries the
    attribution; it must not start with 'solid' or readers mistake the file
    for ASCII STL."""
    v = np.asarray(vertices_mm, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    n = np.divide(n, length[:, None], out=np.zeros_like(n), where=length[:, None] > 0)

    rec = np.empty(len(f), dtype=_RECORD)
    rec["normal"] = n
    rec["v1"], rec["v2"], rec["v3"] = a, b, c
    rec["attr"] = 0

    head = header.encode("ascii", errors="replace")[:80]
    if head.lower().startswith(b"solid"):
        head = b"binary " + head
    head = head.ljust(80, b"\0")
    return head + np.uint32(len(f)).tobytes() + rec.tobytes()


def read_stl(data: bytes) -> trimesh.Trimesh:
    """Load an STL for validation; coincident vertices are merged so that
    watertightness can be judged."""
    return trimesh.load(io.BytesIO(data), file_type="stl", process=True)
