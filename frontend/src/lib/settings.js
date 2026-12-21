/* The project's settings: defaults (mirroring backend/constants.py, whose
   comments name each value's source) and the translation into the API's
   GenerateRequest. Numeric fields are kept as strings while editing so a
   half-typed value never snaps. */

import { extentMeters } from './geometry.js';

// Nominal cell size per dataset, metres (constants.DATASET_RESOLUTION_M).
// The first three read public tiles directly, no API key (D-11).
export const DATASETS = [
  { value: 'USGS10m_aws', label: 'USGS 3DEP 10 m', note: 'US, no key', resM: 10 },
  { value: 'USGS30m_aws', label: 'USGS 3DEP 30 m', note: 'US, no key', resM: 30 },
  { value: 'COP30_aws', label: 'Copernicus GLO-30', note: 'global, no key', resM: 30 },
  { value: 'USGS10m', label: 'USGS 3DEP 10 m', note: 'US, OpenTopography key', resM: 10 },
  { value: 'USGS30m', label: 'USGS 3DEP 30 m', note: 'US, OpenTopography key', resM: 30 },
  { value: 'COP30', label: 'Copernicus GLO-30', note: 'global, OpenTopography key', resM: 30 },
  { value: 'COP90', label: 'Copernicus GLO-90', note: 'global 90 m, OpenTopography key', resM: 90 },
  { value: 'SRTMGL1', label: 'SRTM GL1 30 m', note: '60°N–56°S, OpenTopography key', resM: 30 },
  { value: 'NASADEM', label: 'NASADEM 30 m', note: '60°N–56°S, OpenTopography key', resM: 30 },
  { value: 'AW3D30', label: 'ALOS World 3D 30 m', note: 'global, OpenTopography key', resM: 30 },
];

// One extrusion line of a 0.4 mm nozzle (constants.EXTRUSION_LINE_WIDTH_MM,
// user-provided 2026-09-03): the auto-resolution target (F-34).
export const EXTRUSION_LINE_WIDTH_MM = 0.42;

// Must name the same classes as constants.ROAD_WIDTHS_MM: the backend carves
// only those (a test in backend/tests/test_roads.py keeps them in step).
export const ROAD_CLASSES = [
  { key: 'motorway', label: 'Motorway', width: '0.8' },
  { key: 'trunk', label: 'Trunk', width: '0.7' },
  { key: 'primary', label: 'Primary', width: '0.6' },
  { key: 'secondary', label: 'Secondary', width: '0.5' },
  { key: 'tertiary', label: 'Tertiary', width: '0.5' },
  { key: 'unclassified', label: 'Unclassified', width: '0.5' },
  { key: 'residential', label: 'Residential', width: '0.5' },
];

// The two presets next to the class checkboxes (F-64): every class, or the
// major roads only. The checkboxes stay for fine control.
export const ROAD_PRESETS = {
  all: ROAD_CLASSES.map((c) => c.key),
  major: ['motorway', 'trunk', 'primary', 'secondary'],
};

// The small-feature cleanup's Auto rule (F-73), mirroring the CLEANUP_*
// constants in backend/constants.py, which give the reasoning. A patch or
// pond must print at least `patchLines` extrusion lines across, at least a
// `minCells` block of grid cells, and at least this fraction of the print's
// area; a thin piece goes only when it is also under that minimum, and the
// strip width is the narrowest road the printer makes; gaps under two walls
// of terrain between patches are filled.
export const CLEANUP_RULE = {
  patchLines: 3,
  minCells: 4,
  patchAreaFraction: 1 / 12000,
  pondAreaFraction: 1 / 24000,
  stripMm: Math.min(...ROAD_CLASSES.map((c) => Number(c.width))),
  gapLines: 2,
};

/** Settings with the road classes of `preset` on and the rest off. */
export function withRoadPreset(settings, preset) {
  const keys = ROAD_PRESETS[preset];
  const classes = {};
  ROAD_CLASSES.forEach((c) => {
    classes[c.key] = { ...settings.layers.roads.classes[c.key], on: keys.includes(c.key) };
  });
  return {
    ...settings,
    layers: { ...settings.layers, roads: { ...settings.layers.roads, classes } },
  };
}

export const DEFAULT_SETTINGS = {
  dataset: 'USGS10m_aws',
  resolution: { auto: true, downsample: '1', upsample: '1' },
  sizing: {
    targetMaxMm: '200',
    zScale: '2',
    baseMm: '2',
    cleanEdges: false,
    clipShape: 'largest', // largest | square | custom
    clipSide: '',
    clipWidth: '',
    clipHeight: '',
  },
  layers: {
    water: {
      enabled: true,
      sea: true,
      // The ocean inside a drawn rectangle (F-63): 'fill' prints it as flat
      // water out to the edges (a solid slab), 'cut' leaves it unprinted.
      ocean: 'fill',
      lakes: true,
      streams: true,
      namedOnly: true,
      seaLevel: '0.5',
      // Ocean rim around the coastal edges, print mm (constants.RIM_WIDTH_MM, F-53).
      rim: true,
      rimWidth: '2',
      recess: '0.6',
      river: '1.6',
      stream: '1.0',
      brook: '0.6',
      streamDepth: '0.4',
    },
    roads: {
      enabled: true,
      depth: '0.4',
      classes: ROAD_CLASSES.reduce((acc, c) => {
        acc[c.key] = { on: true, width: c.width };
        return acc;
      }, {}),
    },
    buildings: { enabled: false, heightScale: '1', minFootprint: '1', minHeight: '0' },
    // Woods (landuse=forest, natural=wood) are off by default (F-72).
    parks: { enabled: false, woods: false, recess: '0.4' },
    // Small features that don't print well go back to terrain (F-73): each
    // is 'auto' (the rule in autoCleanup) or a typed value; 0 turns it off.
    // keepNamed: a named park or pond stays at the printability floor
    // whatever the minimums say (F-76).
    cleanup: { minPatch: 'auto', minPond: 'auto', minStrip: 'auto', fillGap: 'auto', keepNamed: true },
  },
};

const num = (v, fallback = 0) => {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
};

/** The downsample/upsample pair that lands one cell nearest the extrusion
    width, never coarser (F-34). Null until an area is set. */
export function autoResolution(area, dataset, targetMaxMm) {
  const ds = DATASETS.find((d) => d.value === dataset);
  const extents = area ? extentMeters(area) : null;
  const target = num(targetMaxMm);
  if (!ds || !extents || target <= 0) return null;
  const cellAt1x = ds.resM * (target / extents.maxM);
  if (cellAt1x < EXTRUSION_LINE_WIDTH_MM) {
    const down = Math.floor(EXTRUSION_LINE_WIDTH_MM / cellAt1x);
    return { downsample: Math.min(20, Math.max(1, down)), upsample: 1 };
  }
  const up = Math.ceil(cellAt1x / EXTRUSION_LINE_WIDTH_MM);
  return { downsample: 1, upsample: Math.min(4, Math.max(1, up)) };
}

/** Approximate print size of one cell (mm) and triangle count for the
    readout; the backend measures the real raster. */
export function resolutionReadout(area, settings) {
  const ds = DATASETS.find((d) => d.value === settings.dataset);
  const extents = area ? extentMeters(area) : null;
  const target = num(settings.sizing.targetMaxMm);
  if (!ds || !extents || target <= 0) return null;
  const down = Math.max(1, num(settings.resolution.downsample, 1));
  const up = Math.max(1, num(settings.resolution.upsample, 1));
  const effResM = (ds.resM * down) / up;
  const cellMm = effResM * (target / extents.maxM);
  const cells = (extents.widthM / effResM) * (extents.heightM / effResM);
  return { cellMm, triangles: 4 * cells, extents };
}

/** The small-feature thresholds the Auto rule gives for this area and print
    (F-73), to 0.01: minPatch and minPond in mm², minStrip and fillGap in
    mm. The print's area is the long side by the short side the area's
    shape gives it (the clip's exact dimensions when set). Without an area
    the shape is unknown, so only the floors apply. */
export function autoCleanup(area, settings) {
  const line = EXTRUSION_LINE_WIDTH_MM;
  const readout = resolutionReadout(area, settings);
  const cell = readout ? readout.cellMm : 0;
  const dims = clipDims(settings.sizing);
  let printArea = 0;
  if (dims) printArea = dims.w * dims.h;
  else if (readout) {
    const long = num(settings.sizing.targetMaxMm);
    const { widthM, heightM, maxM } = readout.extents;
    printArea = long * ((long * Math.min(widthM, heightM)) / maxM);
  }
  const floor = (CLEANUP_RULE.patchLines * line) ** 2;
  const cellsFloor = CLEANUP_RULE.minCells * cell * cell;
  const r2 = (v) => Math.round(v * 100) / 100;
  return {
    minPatch: r2(Math.max(floor, cellsFloor, printArea * CLEANUP_RULE.patchAreaFraction)),
    minPond: r2(Math.max(floor, cellsFloor, printArea * CLEANUP_RULE.pondAreaFraction)),
    minStrip: r2(Math.max(CLEANUP_RULE.stripMm, line, cell)),
    fillGap: r2(CLEANUP_RULE.gapLines * line),
  };
}

/** The clip dimensions the settings ask for, or null. */
function clipDims(sizing) {
  if (!sizing.cleanEdges) return null;
  if (sizing.clipShape === 'square' && num(sizing.clipSide) > 0) {
    return { w: num(sizing.clipSide), h: num(sizing.clipSide) };
  }
  if (sizing.clipShape === 'custom' && num(sizing.clipWidth) > 0 && num(sizing.clipHeight) > 0) {
    return { w: num(sizing.clipWidth), h: num(sizing.clipHeight) };
  }
  return null;
}

/** The terrain's relief in print mm: the highest point of the terrain
    surface above its lowest (the base excluded). Exact from the model when
    it was generated with the current exaggeration and size; otherwise an
    estimate, the model's relief scaled by the change in both. Null without
    a model (the caller passes none when the area has changed since). */
export function reliefReadout(model, settings) {
  if (!model || !model.settings?.sizing) return null;
  const then = model.settings.sizing;
  const reliefThen = (model.elevation_max_m - model.z0_m) * model.z_scale * model.mm_per_m;
  const zNow = num(settings.sizing.zScale, model.z_scale);
  const dimsNow = clipDims(settings.sizing);
  const dimsThen = then.clip_width_mm && then.clip_height_mm;
  let ratio;
  if (dimsNow && dimsThen) ratio = dimsNow.w / then.clip_width_mm;
  else if (!dimsNow && !dimsThen) ratio = num(settings.sizing.targetMaxMm, then.target_max_mm) / then.target_max_mm;
  else {
    const nowLong = dimsNow ? Math.max(dimsNow.w, dimsNow.h) : num(settings.sizing.targetMaxMm);
    ratio = nowLong / Math.max(model.size_mm[0], model.size_mm[1]);
  }
  const exact = zNow === model.z_scale && ratio === 1;
  return { mm: reliefThen * (zNow / model.z_scale) * ratio, exact };
}

/** Settings -> GenerateRequest body. */
export function buildGenerateRequest(area, s) {
  const w = s.layers.water;
  const r = s.layers.roads;
  const b = s.layers.buildings;
  const p = s.layers.parks;
  const classes = ROAD_CLASSES.filter((c) => r.classes[c.key].on).map((c) => c.key);
  const etch = {};
  ROAD_CLASSES.forEach((c) => {
    etch[c.key] = { width_mm: num(r.classes[c.key].width), depth_mm: num(r.depth) };
  });
  const dims = clipDims(s.sizing);
  const clip = dims ? { clip_width_mm: dims.w, clip_height_mm: dims.h } : {};
  const auto = autoCleanup(area, s);
  const c = s.layers.cleanup;
  const threshold = (key) => (c[key] === 'auto' ? auto[key] : Math.max(0, num(c[key])));
  return {
    area,
    dem_dataset: s.dataset,
    resolution: {
      downsample: Math.max(1, num(s.resolution.downsample, 1)),
      upsample: Math.max(1, num(s.resolution.upsample, 1)),
    },
    sizing: {
      target_max_mm: num(s.sizing.targetMaxMm, 200),
      z_scale: num(s.sizing.zScale, 1),
      base_thickness_mm: num(s.sizing.baseMm, 2),
      clean_edges: s.sizing.cleanEdges,
      ...clip,
    },
    layers: {
      water: {
        enabled: w.enabled,
        sea: w.sea,
        ocean: w.ocean,
        lakes: w.lakes,
        streams: w.streams,
        named_only: w.namedOnly,
        sea_level_m: num(w.seaLevel),
        rim: w.rim,
        rim_mm: Math.max(0, num(w.rimWidth)),
        recess_mm: num(w.recess),
        stream_widths_mm: { river: num(w.river), stream: num(w.stream), brook: num(w.brook) },
        stream_depth_mm: num(w.streamDepth),
      },
      roads: { enabled: r.enabled && classes.length > 0, classes, etch },
      buildings: {
        enabled: b.enabled,
        height_scale: Math.max(0.01, num(b.heightScale, 1)),
        min_footprint_mm2: Math.max(0, num(b.minFootprint)),
        min_height_mm: Math.max(0, num(b.minHeight)),
      },
      parks: { enabled: p.enabled, woods: p.woods, recess_mm: num(p.recess) },
      cleanup: {
        min_patch_mm2: threshold('minPatch'),
        min_pond_mm2: threshold('minPond'),
        min_strip_mm: threshold('minStrip'),
        fill_gap_mm: threshold('fillGap'),
        keep_named: c.keepNamed !== false,
      },
    },
  };
}
