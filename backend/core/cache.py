"""A flat file cache for fetched inputs (DEM GeoTIFFs, Overpass responses).

The public data providers ask for sensible request volumes; regenerating the
same area while tuning a print is the common case, so the raw responses are
kept on disk under `data/cache/` (gitignored) and keyed by a hash of the
request. One function, no classes: `cached(kind, key, fetch, ttl_s)`."""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import config

CACHE_ROOT = config.REPO_ROOT / "data" / "cache"


def cache_key(*parts: object) -> str:
    """A stable hex key for any JSON-serializable request description."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def cached(
    kind: str, key: str, fetch: Callable[[], bytes], ttl_s: float | None = None
) -> bytes:
    """Return the cached bytes for (kind, key), or fetch, store and return
    them. `ttl_s=None` never expires. A stale or unreadable file is refetched."""
    path = CACHE_ROOT / kind / f"{key}.bin"
    try:
        if path.exists() and (
            ttl_s is None or time.time() - path.stat().st_mtime < ttl_s
        ):
            return path.read_bytes()
    except OSError:
        pass
    data = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return data


def cache_path(kind: str, key: str) -> Path:
    return CACHE_ROOT / kind / f"{key}.bin"
