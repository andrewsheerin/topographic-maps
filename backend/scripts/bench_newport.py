"""Time the pipeline on Newport, RI at typical settings, step by step, then
export and validate both formats.

Run from the repo root:
    .venv/Scripts/python.exe backend/scripts/bench_newport.py [full|terrain]

`full` (default) is a 200 mm USGS 10 m print with roads, water (sea + lakes +
streams), buildings and parks; `terrain` has every layer off (no Overpass).
The first run of an area downloads; the second hits data/cache (DEM and OSM
responses). Settings mirror what the UI sends.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import trimesh  # noqa: E402

from core import pipeline, places  # noqa: E402
from core.model import export_3mf_bytes, export_stl_bytes  # noqa: E402
from core.stl import read_stl  # noqa: E402
from core.threemf import read_3mf  # noqa: E402
from models.schemas import GenerateRequest  # noqa: E402

NEWPORT_GEOID = "4400549960"  # TIGER county subdivision: Newport city, RI

# Bench-only colors; they are not defaults anywhere in the app.
COLORS = {
    "terrain": "#D9CBA3",
    "water": "#2B6CB0",
    "roads": "#3A3A3A",
    "parks": "#6FA85C",
    "buildings": "#B8B8B8",
}
BANDS = [
    {"upto_m": 10.0, "color": "#C8D8A8"},
    {"upto_m": 40.0, "color": "#8FAE6A"},
    {"upto_m": None, "color": "#6B7F4E"},
]


def request(mode: str) -> GenerateRequest:
    on = mode == "full"
    return GenerateRequest(
        area=places.get_place(NEWPORT_GEOID)["geometry"],
        dem_dataset="USGS10m",
        resolution={"downsample": 1, "upsample": 1},
        sizing={"target_max_mm": 200.0, "z_scale": 2.0, "base_thickness_mm": 2.0},
        layers={
            "water": {"enabled": on},
            "roads": {"enabled": on},
            "buildings": {"enabled": on},
            "parks": {"enabled": on},
        },
    )


def main(mode: str = "full") -> None:
    t0 = time.perf_counter()

    def progress(step, frac, detail):
        print(f"  [{time.perf_counter() - t0:6.1f} s] {step:<9} {frac:4.0%}  {detail}")

    model = pipeline.generate(request(mode), progress)
    gen_s = time.perf_counter() - t0
    print(f"\n== {mode}: generated in {gen_s:.1f} s")
    for k, v in model.timings.items():
        print(f"  {v:7.2f} s  {k}")
    print(
        f"  size {tuple(round(v, 2) for v in model.size_mm)} mm, cell {model.cell_mm:.3f} mm"
    )
    for p in model.parts:
        s = p.summary()
        extra = f", {s['count']} buildings" if "count" in s else ""
        print(
            f"  {p.name:<10} {s['faces']:>9,} faces  {s['volume_mm3']:>10,.0f} mm³{extra}"
        )
    print(f"  counts: {model.counts}")

    include = [p.key for p in model.parts]
    t = time.perf_counter()
    stl = export_stl_bytes(model, ["terrain", "buildings"])
    t_stl = time.perf_counter() - t
    t = time.perf_counter()
    mf_feature = export_3mf_bytes(
        model, mode="feature", colors=COLORS, bands=None, include=include
    )
    t_3mf = time.perf_counter() - t
    t = time.perf_counter()
    mf_bands = export_3mf_bytes(
        model, mode="elevation", colors=COLORS, bands=BANDS, include=include
    )
    t_3mf_b = time.perf_counter() - t
    print(
        f"\n  export: STL {t_stl:.2f} s ({len(stl) / 1e6:.1f} MB) · "
        f"3MF by feature {t_3mf:.2f} s ({len(mf_feature) / 1e6:.1f} MB) · "
        f"3MF by elevation {t_3mf_b:.2f} s ({len(mf_bands) / 1e6:.1f} MB)"
    )

    # Validate: reload both, check watertightness and the printed size.
    t = time.perf_counter()
    m = read_stl(stl)
    ext = m.bounds[1] - m.bounds[0]
    print(
        f"  STL reload: watertight={m.is_watertight} "
        f"size={tuple(round(v, 3) for v in ext)} ({time.perf_counter() - t:.1f} s)"
    )
    t = time.perf_counter()
    parts = read_3mf(mf_feature)
    for p in parts:
        pm = trimesh.Trimesh(p.vertices_mm, p.faces, process=False)
        e = pm.bounds[1] - pm.bounds[0]
        print(
            f"  3MF {p.name:<10} color {p.color} watertight={pm.is_watertight} "
            f"size={tuple(round(v, 3) for v in e)}"
        )
    print(f"  3MF reload took {time.perf_counter() - t:.1f} s")
    print(f"\n  total wall time {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
