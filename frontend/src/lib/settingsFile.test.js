// The settings file (F-65): save, load, and the same request comes back.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { DEFAULT_COLORS } from './colors.js';
import { DEFAULT_SETTINGS, buildGenerateRequest, withRoadPreset } from './settings.js';
import {
  SETTINGS_FILE_VERSION,
  merge,
  parseSettingsFile,
  settingsFile,
  settingsFileName,
} from './settingsFile.js';

const AREA = {
  type: 'Feature',
  properties: {},
  geometry: {
    type: 'Polygon',
    coordinates: [[[-70.7, 41.5], [-69.9, 41.5], [-69.9, 42.1], [-70.7, 42.1], [-70.7, 41.5]]],
  },
};

function capeSettings() {
  const s = withRoadPreset(DEFAULT_SETTINGS, 'major');
  return {
    ...s,
    sizing: { ...s.sizing, targetMaxMm: '235', zScale: '15' },
    layers: {
      ...s.layers,
      water: { ...s.layers.water, ocean: 'fill', rim: false },
      parks: { enabled: true, woods: true, recess: '0.4' },
      // One typed, one off, two on Auto (F-73); named features not kept (F-76).
      cleanup: { minPatch: '4', minPond: 'auto', minStrip: '0', fillGap: 'auto', keepNamed: false },
    },
  };
}

test('save then load gives the same request, area and colors', () => {
  const settings = capeSettings();
  const colors = { ...DEFAULT_COLORS, bands: [{ upto: '10', color: '#AABBCC' }, { upto: '', color: '#112233' }] };
  const areaSource = { label: 'Drawn shape' };
  const text = JSON.stringify(settingsFile({ area: AREA, areaSource, settings, colors }));
  const loaded = parseSettingsFile(text);
  assert.deepEqual(loaded.area, AREA);
  assert.deepEqual(loaded.areaSource, areaSource);
  assert.deepEqual(loaded.settings, settings);
  assert.deepEqual(loaded.colors, colors);
  assert.deepEqual(buildGenerateRequest(loaded.area, loaded.settings), buildGenerateRequest(AREA, settings));
  assert.equal(JSON.parse(text).version, SETTINGS_FILE_VERSION);
});

test('an older file takes the defaults for settings it lacks', () => {
  const old = {
    app: 'Topo Maps',
    version: 1,
    area: AREA,
    settings: { sizing: { targetMaxMm: '120' }, layers: { water: { enabled: false } } },
  };
  const loaded = parseSettingsFile(JSON.stringify(old));
  assert.equal(loaded.settings.sizing.targetMaxMm, '120');
  assert.equal(loaded.settings.sizing.zScale, DEFAULT_SETTINGS.sizing.zScale);
  assert.equal(loaded.settings.layers.water.enabled, false);
  assert.equal(loaded.settings.layers.water.ocean, 'fill');
  assert.deepEqual(loaded.settings.layers.roads, DEFAULT_SETTINGS.layers.roads);
  assert.deepEqual(loaded.colors, DEFAULT_COLORS);
  assert.deepEqual(loaded.areaSource, { label: 'Loaded area' });
});

test('a file from before the woods and small-feature controls loads with woods off and Auto everywhere', () => {
  const old = {
    app: 'Topo Maps',
    version: 1,
    area: AREA,
    settings: { layers: { parks: { enabled: true, recess: '0.3' } } },
  };
  const loaded = parseSettingsFile(JSON.stringify(old));
  assert.deepEqual(loaded.settings.layers.parks, { enabled: true, woods: false, recess: '0.3' });
  assert.deepEqual(loaded.settings.layers.cleanup, {
    minPatch: 'auto',
    minPond: 'auto',
    minStrip: 'auto',
    fillGap: 'auto',
    keepNamed: true,
  });
});

test('merge keeps the defaults shape and drops unknown keys', () => {
  const out = merge({ a: 1, b: { c: 'x', d: true }, list: [], open: {} }, { a: 2, b: { c: 'y', zz: 1 }, list: [1], open: { k: 1 }, gone: 5 });
  assert.deepEqual(out, { a: 2, b: { c: 'y', d: true }, list: [1], open: { k: 1 } });
  // A wrong kind of value keeps the default.
  assert.deepEqual(merge({ a: 1, list: [] }, { a: 'no', list: 'no' }), { a: 1, list: [] });
});

test('bad files say what is wrong', () => {
  assert.throws(() => parseSettingsFile('not json'), /not JSON/);
  assert.throws(() => parseSettingsFile('{"hello": 1}'), /not a Topo Maps settings file/);
  assert.throws(() => parseSettingsFile(JSON.stringify({ app: 'Topo Maps', version: 99 })), /version 99/);
});

test('the file is named after the area', () => {
  assert.equal(settingsFileName({ label: 'Newport, RI' }), 'topo-maps-newport-ri.json');
  assert.equal(settingsFileName(null), 'topo-maps-settings.json');
});
