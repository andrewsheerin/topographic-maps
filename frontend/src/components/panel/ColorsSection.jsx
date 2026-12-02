import Button from '../ui/Button.jsx';
import Section from '../ui/Section.jsx';
import Segmented from '../ui/Segmented.jsx';
import {
  BAND_PALETTES,
  HEX_RE,
  PART_KEYS,
  PART_LABELS,
  bandsComplete,
  proposeBands,
} from '../../lib/colors.js';
import styles from './ColorsSection.module.css';

const MODES = [
  { value: 'feature', label: 'By feature', title: 'One colour per part: land, water, roads…' },
  { value: 'elevation', label: 'By elevation', title: 'Terrain in elevation bands; other parts keep their colour' },
];

function ColorInput({ id, value, onChange, label }) {
  const valid = HEX_RE.test(value);
  return (
    <span className={styles.colorInput}>
      <input
        type="color"
        aria-label={`${label} colour`}
        value={valid ? value : '#888888'}
        onChange={(e) => onChange(e.target.value.toUpperCase())}
      />
      <input
        id={id}
        type="text"
        className={styles.hex}
        value={value}
        aria-label={`${label} hex`}
        aria-invalid={!valid}
        onChange={(e) => onChange(e.target.value)}
        placeholder="#RRGGBB"
      />
    </span>
  );
}

/**
 * Live colouring of the model: by feature (one colour per part) or by
 * elevation bands on the terrain. Every change recolours the viewer at once;
 * the same choices drive the 3MF export.
 */
export default function ColorsSection({ colors, presentKeys, model, onChange, nColors }) {
  const { mode, parts, bands, visible } = colors;
  const present = presentKeys.length ? PART_KEYS.filter((k) => presentKeys.includes(k)) : PART_KEYS;
  const nonTerrain = present.filter((k) => k !== 'terrain');

  const setBand = (i, field, value) =>
    onChange({ bands: bands.map((b, j) => (j === i ? { ...b, [field]: value } : b)) });
  const addBand = () =>
    onChange({
      bands: [...bands.slice(0, -1), { upto: '', color: '#888888' }, bands[bands.length - 1]],
    });
  const removeBand = (i) => bands.length > 1 && onChange({ bands: bands.filter((_, j) => j !== i) });
  const applyPalette = (name) => {
    const palette = BAND_PALETTES[name];
    if (model) {
      onChange({ bands: proposeBands(model.elevation_min_m, model.elevation_max_m, palette) });
    } else {
      onChange({ bands: palette.map((c, i) => ({ upto: bands[i]?.upto ?? '', color: c })) });
    }
  };

  return (
    <Section step="4" title="Colours" summary={`${nColors} ${nColors === 1 ? 'filament' : 'filaments'}`}>
      <Segmented value={mode} options={MODES} onChange={(v) => onChange({ mode: v })} ariaLabel="Colour mode" />

      {mode === 'feature' && (
        <PartRow
          keyName="terrain"
          color={parts.terrain}
          visible
          canHide={false}
          onColor={(v) => onChange({ parts: { ...parts, terrain: v } })}
        />
      )}

      {mode === 'elevation' && (
        <div className={styles.bands}>
          <div className={styles.bandHeader}>
            <span>Terrain bands, low to high</span>
            <select
              aria-label="Palette preset"
              value=""
              onChange={(e) => e.target.value && applyPalette(e.target.value)}
            >
              <option value="">Palette…</option>
              {Object.keys(BAND_PALETTES).map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
          {bands.map((b, i) => {
            const last = i === bands.length - 1;
            return (
              <div className={styles.bandRow} key={i}>
                <ColorInput id={`band-color-${i}`} label={`Band ${i + 1}`} value={b.color} onChange={(v) => setBand(i, 'color', v)} />
                {last ? (
                  <span className={styles.upto}>and above</span>
                ) : (
                  <span className={styles.uptoField}>
                    <span className={styles.upto}>up to</span>
                    <input
                      type="number"
                      aria-label={`Band ${i + 1} upper elevation (m)`}
                      value={b.upto}
                      onChange={(e) => setBand(i, 'upto', e.target.value)}
                    />
                    <span className={styles.unit}>m</span>
                  </span>
                )}
                <Button size="sm" variant="ghost" aria-label={`Remove band ${i + 1}`} disabled={bands.length <= 1} onClick={() => removeBand(i)}>
                  ✕
                </Button>
              </div>
            );
          })}
          <div className={styles.bandActions}>
            <Button size="sm" onClick={addBand} disabled={bands.length >= 16}>
              Add band
            </Button>
            {model && (
              <Button size="sm" variant="ghost" onClick={() => onChange({ bands: proposeBands(model.elevation_min_m, model.elevation_max_m, bands.map((b) => b.color)) })}>
                Spread evenly ({Math.round(model.elevation_min_m)}–{Math.round(model.elevation_max_m)} m)
              </Button>
            )}
          </div>
          {!bandsComplete(bands) && (
            <p className={styles.warn}>Every band needs a colour and, except the top one, an elevation.</p>
          )}
        </div>
      )}

      {nonTerrain.length > 0 && (
        <div className={styles.parts}>
          {nonTerrain.map((key) => (
            <PartRow
              key={key}
              keyName={key}
              color={parts[key]}
              visible={visible[key] !== false}
              canHide
              onColor={(v) => onChange({ parts: { ...parts, [key]: v } })}
              onVisible={(v) => onChange({ visible: { ...visible, [key]: v } })}
            />
          ))}
        </div>
      )}
      <p className={styles.note}>
        Each part prints in its own filament; the count above is the AMS slots you will need.
      </p>
    </Section>
  );
}

function PartRow({ keyName, color, visible, canHide, onColor, onVisible }) {
  return (
    <div className={styles.partRow} data-hidden={!visible}>
      {canHide ? (
        <label className={styles.partLabel}>
          <input type="checkbox" checked={visible} onChange={(e) => onVisible(e.target.checked)} />
          {PART_LABELS[keyName]}
        </label>
      ) : (
        <span className={styles.partLabel}>{PART_LABELS[keyName]}</span>
      )}
      <ColorInput id={`color-${keyName}`} label={PART_LABELS[keyName]} value={color} onChange={onColor} />
    </div>
  );
}
