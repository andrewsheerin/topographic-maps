"""Ensure backend/ is importable as the app root during tests, so tests can do
`from core.mesh import ...` regardless of the working directory pytest picks,
and load `config` first so PROJ uses rasterio's own database."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402, F401
