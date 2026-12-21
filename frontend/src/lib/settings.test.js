// The settings module, run by `npm test` (Node's own test runner, no
// dependency): the road presets (F-64), the request the UI builds, and the
// relief readout (the Size summary's mm figure).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { extentMeters } from './geometry.js';
import {
  CLEANUP_RULE,
  DEFAULT_SETTINGS,
  EXTRUSION_LINE_WIDTH_MM,
  ROAD_CLASSES,
  ROAD_PRESETS,
  autoCleanup,
  buildGenerateRequest,
  reliefReadout,
  withRoadPreset,
} from './settings.js';

const AREA = {
  type: 'Feature',
  properties: {},
  geometry: {
    type: 'Polygon',
    coordinates: [[[-70.7, 41.5], [-69.9, 41.5], [-69.9, 42.1], [-70.7, 42.1], [-70.7, 41.5]]],
  },
};

test('the major-roads preset is motorway, trunk, primary and secondary', () => {
  assert.deepEqual(ROAD_PRESETS.major, ['motorway', 'trunk', 'primary', 'secondary']);
  assert.deepEqual(ROAD_PRESETS.all, ROAD_CLASSES.map((c) => c.key));
  assert.ok(ROAD_PRESETS.all.includes('unclassified'));
});

test('a preset turns its classes on and the rest off, keeping the widths', () => {
  const custom = {
    ...DEFAULT_SETTINGS,
    layers: {
      ...DEFAULT_SETTINGS.layers,
      roads: {
        ...DEFAULT_SETTINGS.layers.roads,
        classes: { ...DEFAULT_SETTINGS.layers.roads.classes, motorway: { on: false, width: '1.2' } },
      },
    },
  };
  const major = withRoadPreset(custom, 'major');
  const req = buildGenerateRequest(AREA, major);
  assert.deepEqual(req.layers.roads.classes, ['motorway', 'trunk', 'primary', 'secondary']);
  assert.equal(major.layers.roads.classes.motorway.width, '1.2'); // widths untouched
  assert.equal(req.layers.roads.etch.motorway.width_mm, 1.2);
  const all = withRoadPreset(major, 'all');
  assert.deepEqual(buildGenerateRequest(AREA, all).layers.roads.classes, ROAD_PRESETS.all);
  // Nothing else in the settings moves.
  assert.deepEqual({ ...major, layers: null }, { ...custom, layers: null });
});

test('the request carries the ocean mode and the defaults mirror the backend', () => {
  const req = buildGenerateRequest(AREA, DEFAULT_SETTINGS);
  assert.equal(req.layers.water.ocean, 'fill');
  assert.equal(req.layers.water.sea, true);
  assert.equal(req.sizing.target_max_mm, 200);
  assert.equal(req.sizing.clean_edges, false);
  assert.equal(req.layers.roads.etch.unclassified.width_mm, 0.5);
  assert.equal(req.layers.parks.woods, false);
});

const withSize = (mm) => ({ ...DEFAULT_SETTINGS, sizing: { ...DEFAULT_SETTINGS.sizing, targetMaxMm: String(mm) } });
const near = (a, b) => assert.ok(Math.abs(a - b) < 0.011, `${a} vs ${b}`);

test('the auto thresholds scale with the print area and never fall below the floors', () => {
  // The area's shape gives the short side; the print's area sets the minimums.
  const ext = extentMeters(AREA);
  const printArea = (long) => long * ((long * Math.min(ext.widthM, ext.heightM)) / ext.maxM);
  const floor = (CLEANUP_RULE.patchLines * EXTRUSION_LINE_WIDTH_MM) ** 2; // 1.59 mm²
  const at200 = autoCleanup(AREA, withSize(200));
  near(at200.minPatch, printArea(200) / 12000);
  near(at200.minPond, printArea(200) / 24000);
  // Twice the side, four times the minimum.
  near(autoCleanup(AREA, withSize(400)).minPatch, printArea(400) / 12000);
  near(autoCleanup(AREA, withSize(400)).minPatch, 4 * at200.minPatch);
  // A small print lands on the printability floor, three lines square.
  const at100 = autoCleanup(AREA, withSize(100));
  near(at100.minPatch, floor);
  near(at100.minPond, floor);
  // The strip is the narrowest road, the gap two walls; neither moves with the size.
  assert.equal(at200.minStrip, 0.5);
  assert.equal(at100.minStrip, 0.5);
  near(at200.fillGap, 2 * EXTRUSION_LINE_WIDTH_MM);
  // A coarse grid lifts the strip to one cell and the areas to a 2 x 2 block.
  const coarse = { ...withSize(200), resolution: { auto: false, downsample: '20', upsample: '1' } };
  const cell = 200 * 10 * 20 / ext.maxM; // ≈ 0.6 mm
  near(autoCleanup(AREA, coarse).minStrip, cell);
  assert.ok(autoCleanup(AREA, coarse).minPatch >= 4 * cell * cell - 0.011);
  // No area: the floors alone.
  assert.deepEqual(autoCleanup(null, DEFAULT_SETTINGS), {
    minPatch: Math.round(floor * 100) / 100,
    minPond: Math.round(floor * 100) / 100,
    minStrip: 0.5,
    fillGap: Math.round(2 * EXTRUSION_LINE_WIDTH_MM * 100) / 100,
  });
});

test('a typed threshold wins over Auto and 0 turns a filter off', () => {
  const auto = autoCleanup(AREA, DEFAULT_SETTINGS);
  const req = buildGenerateRequest(AREA, DEFAULT_SETTINGS);
  assert.deepEqual(req.layers.cleanup, {
    min_patch_mm2: auto.minPatch,
    min_pond_mm2: auto.minPond,
    min_strip_mm: auto.minStrip,
    fill_gap_mm: auto.fillGap,
    keep_named: true,
  });
  const typed = {
    ...DEFAULT_SETTINGS,
    layers: {
      ...DEFAULT_SETTINGS.layers,
      cleanup: { minPatch: '4', minPond: 'auto', minStrip: '0', fillGap: '-1', keepNamed: false },
    },
  };
  const c = buildGenerateRequest(AREA, typed).layers.cleanup;
  assert.equal(c.min_patch_mm2, 4);
  assert.equal(c.min_pond_mm2, auto.minPond);
  assert.equal(c.min_strip_mm, 0);
  assert.equal(c.fill_gap_mm, 0); // never negative
  assert.equal(c.keep_named, false);
});

const MODEL = {
  // A 100 m relief printed at 1/3 mm per m with 2x exaggeration: 66.7 mm.
  elevation_max_m: 100,
  z0_m: 0,
  z_scale: 2,
  mm_per_m: 1 / 3,
  size_mm: [200, 133.3, 70],
  settings: { sizing: { target_max_mm: 200, z_scale: 2, clip_width_mm: null, clip_height_mm: null } },
};

test('the relief readout is exact for the model settings and scales with changes', () => {
  const exact = reliefReadout(MODEL, DEFAULT_SETTINGS);
  assert.ok(exact.exact);
  assert.ok(Math.abs(exact.mm - 200 / 3) < 1e-9);
  const taller = { ...DEFAULT_SETTINGS, sizing: { ...DEFAULT_SETTINGS.sizing, zScale: '3' } };
  const est = reliefReadout(MODEL, taller);
  assert.equal(est.exact, false);
  assert.ok(Math.abs(est.mm - 100) < 1e-9);
  const smaller = { ...DEFAULT_SETTINGS, sizing: { ...DEFAULT_SETTINGS.sizing, targetMaxMm: '100' } };
  assert.ok(Math.abs(reliefReadout(MODEL, smaller).mm - 100 / 3) < 1e-9);
  assert.equal(reliefReadout(null, DEFAULT_SETTINGS), null);
});
