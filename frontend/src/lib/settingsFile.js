/* Save and load the whole setup as one small JSON file (F-65): the area,
   the settings and the colors, so the same print regenerates later. The
   file carries a version; a newer app reads an older file by laying its
   values over the current defaults, so a setting added since takes its
   default and one dropped since disappears. */

import { DEFAULT_COLORS } from './colors.js';
import { DEFAULT_SETTINGS } from './settings.js';

export const SETTINGS_FILE_APP = 'Topo Maps';
export const SETTINGS_FILE_VERSION = 1;

/** The file's contents for the current state. */
export function settingsFile({ area, areaSource, settings, colors }) {
  return {
    app: SETTINGS_FILE_APP,
    version: SETTINGS_FILE_VERSION,
    saved: new Date().toISOString(),
    area,
    areaSource,
    settings,
    colors,
  };
}

/** `topo-maps-<area>.json`, from the area's label. */
export function settingsFileName(areaSource) {
  const slug = (areaSource?.label || 'settings')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40);
  return `topo-maps-${slug || 'settings'}.json`;
}

/** A saved file's text -> { area, areaSource, settings, colors }, each
    complete, or an Error that says what is wrong with the file. */
export function parseSettingsFile(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error('That file is not JSON.');
  }
  if (!data || data.app !== SETTINGS_FILE_APP || typeof data.version !== 'number') {
    throw new Error('That file is not a Topo Maps settings file.');
  }
  if (data.version > SETTINGS_FILE_VERSION) {
    throw new Error(
      `That settings file is version ${data.version}; this app reads up to version ${SETTINGS_FILE_VERSION}.`,
    );
  }
  const area = data.area && data.area.type ? data.area : null;
  return {
    area,
    areaSource: area ? data.areaSource ?? { label: 'Loaded area' } : null,
    settings: merge(DEFAULT_SETTINGS, data.settings),
    colors: merge(DEFAULT_COLORS, data.colors),
  };
}

const isPlain = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

/** `defaults` with `loaded` laid over it, key by key of the defaults: a
    nested object with keys of its own merges the same way; arrays, empty
    objects and scalars are replaced when the file has a value of the same
    kind, and keep their default otherwise. */
export function merge(defaults, loaded) {
  if (!isPlain(loaded)) return defaults;
  const out = {};
  for (const key of Object.keys(defaults)) {
    const d = defaults[key];
    const v = loaded[key];
    if (v === undefined) out[key] = d;
    else if (isPlain(d) && Object.keys(d).length > 0) out[key] = merge(d, v);
    else if (Array.isArray(d)) out[key] = Array.isArray(v) ? v : d;
    else if (isPlain(d)) out[key] = isPlain(v) ? v : d;
    else out[key] = typeof v === typeof d || d === '' ? v : d;
  }
  return out;
}
