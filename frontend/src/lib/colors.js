/* Colour state for the viewer and the exports. Starting palettes are a
   convenience for the live preview (they are aesthetic, not scientific, and
   every value is editable); band cutoffs are absolute metres and get
   proposed from the model's elevation range when none are set. */

export const PART_KEYS = ['terrain', 'water', 'roads', 'parks', 'buildings'];

export const PART_LABELS = {
  terrain: 'Terrain',
  water: 'Water',
  roads: 'Roads',
  parks: 'Parks',
  buildings: 'Buildings',
};

// Andrew's filaments (2026-12-11): Bambu PETG reflex blue, basic pine
// green, gray and white; he also owns black (#000000). Buildings share the
// roads' white so a full model fits four AMS slots.
export const DEFAULT_PART_COLORS = {
  terrain: '#7F7E83',
  water: '#001489',
  roads: '#FFFFFF',
  parks: '#034638',
  buildings: '#FFFFFF',
};

// The panel's starting colour state: by feature, Andrew's filaments, no
// bands yet (proposed from the first model), every part shown.
export const DEFAULT_COLORS = {
  mode: 'feature',
  parts: DEFAULT_PART_COLORS,
  bands: [],
  visible: {},
};

export const BAND_PALETTES = {
  'Alpine': ['#3E6B3A', '#7A9E5B', '#B9A67A', '#8C8273', '#F2F2EE'],
  'Desert': ['#C9A76A', '#D8B77C', '#B9875A', '#8E5E3C', '#5E3F2E'],
  'Monochrome': ['#2B2B2B', '#555555', '#808080', '#AAAAAA', '#D5D5D5'],
  'Topo paper': ['#E7E0C8', '#D8CBA4', '#C3AE7F', '#A98E62', '#7D6646'],
};

export const HEX_RE = /^#[0-9A-Fa-f]{6}$/;

/** Evenly split [minM, maxM] into `n` bands with `colors`, cutoffs rounded
    to a tidy step. The last band is unbounded. */
export function proposeBands(minM, maxM, colors) {
  const n = colors.length;
  const span = Math.max(maxM - minM, 1);
  const raw = span / n;
  const step = niceStep(raw);
  return colors.map((color, i) => ({
    upto: i === n - 1 ? '' : String(Math.round((minM + raw * (i + 1)) / step) * step),
    color,
  }));
}

function niceStep(x) {
  const pow = Math.pow(10, Math.floor(Math.log10(Math.max(x, 1e-6))));
  const f = x / pow;
  if (f < 1.5) return pow;
  if (f < 3.5) return 2 * pow;
  if (f < 7.5) return 5 * pow;
  return 10 * pow;
}

/** Every field present and parseable: cutoffs numeric except the last, all
    colours #RRGGBB. */
export function bandsComplete(bands) {
  if (!bands.length) return false;
  return bands.every((b, i) => {
    if (!HEX_RE.test(b.color)) return false;
    const last = i === bands.length - 1;
    return last || (b.upto !== '' && Number.isFinite(Number(b.upto)));
  });
}

/** Bands sorted by cutoff, as the backend sorts them. */
export function sortedBands(bands) {
  return [...bands].sort((a, b) => {
    const au = a.upto === '' ? Infinity : Number(a.upto);
    const bu = b.upto === '' ? Infinity : Number(b.upto);
    return au - bu;
  });
}

/** Distinct colours the export would use: the AMS slot count. */
export function colorsUsed({ mode, parts, bands, visible }, presentKeys) {
  const used = new Set();
  presentKeys.forEach((key) => {
    if (visible[key] === false) return;
    if (key === 'terrain' && mode === 'elevation') {
      bands.forEach((b) => HEX_RE.test(b.color) && used.add(b.color.toUpperCase()));
    } else if (HEX_RE.test(parts[key])) {
      used.add(parts[key].toUpperCase());
    }
  });
  return used.size;
}
