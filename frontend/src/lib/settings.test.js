// The settings module, run by `npm test` (Node's own test runner, no
// dependency): the road presets (F-64), the request the UI builds, and the
// relief readout (the Size summary's mm figure).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  DEFAULT_SETTINGS,
  ROAD_CLASSES,
  ROAD_PRESETS,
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
