"""Time the pipeline on Newport, RI at typical settings, step by step.

Run from the repo root:  .venv/Scripts/python.exe backend/scripts/bench_newport.py [3mf|stl]

Settings mirror what the UI sends for a 200 mm USGS 10 m print with roads,
water (sea + lakes + streams) and three elevation bands. Network steps vary
run to run; the mesh steps don't.
"""

import functools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shapely.geometry import shape  # noqa: E402

from core import dem as dem_mod  # noqa: E402
from core import mesh as mesh_mod  # noqa: E402
from core import pipeline, places  # noqa: E402
from core import roads as roads_mod  # noqa: E402
from core import threemf as threemf_mod  # noqa: E402
from core import water as water_mod  # noqa: E402

NEWPORT_GEOID = "4400549960"  # TIGER county subdivision: Newport city, RI
TIMES = []


def _wrap(mod, name):
    fn = getattr(mod, name)

    @functools.wraps(fn)
    def timed(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            TIMES.append((f"{mod.__name__}.{name}", time.perf_counter() - t))

    setattr(mod, name, timed)


for _m, _n in [
    (dem_mod, "download_dem"),
    (dem_mod, "clip_dem_by_polygon"),
    (dem_mod, "reproject_dem"),
    (dem_mod, "read_dem"),
    (dem_mod, "upsample_dem"),
    (water_mod, "fetch_water_overpass"),
    (roads_mod, "fetch_roads_geojson_overpass"),
    (mesh_mod, "flatten_sea"),
    (mesh_mod, "flatten_water"),
    (mesh_mod, "carve_streams"),
    (mesh_mod, "carve_roads"),
    (mesh_mod, "dem_to_mesh"),
    (mesh_mod, "add_base"),
    (mesh_mod, "classify_terrain_cells"),
    (mesh_mod, "face_classes_for_solid"),
    (threemf_mod, "write_3mf"),
]:
    _wrap(_m, _n)

ROAD_ETCH = {
    k: {"width_mm": w, "depth_mm": 0.5}
    for k, w in dict(
        motorway=2.0,
        trunk=1.5,
        primary=1.0,
        secondary=0.7,
        tertiary=0.5,
        residential=0.3,
    ).items()
}
WATER = dict(
    lakes=True,
    streams=True,
    sea=True,
    sea_level_m=0.5,
    named_only=True,
    recess_mm=0.6,
    stream_widths_mm={"river": 1.6, "stream": 1.0, "brook": 0.6},
    stream_depth_mm=0.4,
)
# Bench-only colors; they are not defaults anywhere in the app.
COLOR = {
    "water_color": "#2B6CB0",
    "bands": [
        {"upto_m": 10.0, "color": "#C8D8A8"},
        {"upto_m": 40.0, "color": "#8FAE6A"},
        {"upto_m": None, "color": "#6B7F4E"},
    ],
}


def main(which="3mf"):
    poly = shape(places.get_place(NEWPORT_GEOID)["geometry"])
    common = dict(
        polygon_wgs84=poly,
        dem_dataset="USGS10m",
        downsample=1,
        dem_upsample=1,
        z_scale=2.0,
        target_max_mm=200.0,
        base_thickness_mm=2.0,
    )
    t0 = time.perf_counter()
    try:
        if which == "3mf":
            out = pipeline.generate_3mf_from_polygon(
                **common,
                color=COLOR,
                road_levels=list(ROAD_ETCH),
                road_etch=ROAD_ETCH,
                water=WATER,
            )
        elif which == "mesh":
            # No Overpass: sea by elevation only, then the colored 3MF — the
            # geometry and writer costs on their own.
            out = pipeline.generate_3mf_from_polygon(
                **common, color=COLOR, water={**WATER, "lakes": False, "streams": False}
            )
        else:
            out = pipeline.generate_stl_from_polygon(**common, water=WATER)
    finally:
        total = time.perf_counter() - t0
        print(f"\n== {which}: total {total:.1f} s")
        for name, dt in TIMES:
            print(f"  {dt:7.2f} s  {name}")
    print(f"output {os.path.getsize(out) / 1e6:.1f} MB: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "3mf")
