import Button from '../ui/Button.jsx';
import Section from '../ui/Section.jsx';
import { bedFit } from '../../lib/bed.js';
import styles from './ExportSection.module.css';

function fmt(n, d = 1) {
  return Number(n).toFixed(d);
}

/**
 * Export the generated model: a multicolor 3MF (named parts, one filament
 * each) or a single-color STL (terrain + buildings; water and roads are the
 * recesses). Also the model's print check, which counts the prime tower a
 * multicolor print needs beside the model (lib/bed.js).
 */
export default function ExportSection({ model, nColors, bed, busy, onExport, exportStatus }) {
  const size = model?.size_mm;
  const fit = size ? bedFit(size, bed, nColors) : null;
  const bedText = !fit
    ? ''
    : !fit.modelFits
      ? `Larger than the ${bed} mm bed — shrink the longest side`
      : !fit.towerFits
        ? `No room for the prime tower on the ${bed} mm bed: with ${nColors} filaments it needs ${fit.room} mm beside the model, so the shorter side can be at most ${fit.maxShortSide} mm`
        : nColors > 1
          ? `Fits the ${bed} mm bed with the prime tower (${fit.room} mm beside the model)`
          : `Fits the ${bed} mm bed`;
  const checks = model
    ? [
        { ok: fit.fits, text: bedText },
        { ok: model.triangles < 8e6, text: `${model.triangles.toLocaleString()} triangles${model.triangles >= 8e6 ? ' — heavy for the slicer, consider coarsening' : ''}` },
        { ok: nColors <= 4, text: `${nColors} ${nColors === 1 ? 'filament' : 'filaments'}${nColors > 4 ? ' — more than one AMS holds' : ''}` },
        { ok: size[2] >= 1.5, text: `${fmt(size[2])} mm tall${size[2] < 1.5 ? ' — raise the exaggeration or the base' : ''}` },
      ]
    : [];

  return (
    <Section step="5" title="Export" summary={model ? `${fmt(size[0])} × ${fmt(size[1])} mm` : 'generate first'}>
      {!model && (
        <p className={styles.note}>
          Generate a model to export it. The 3MF opens in Bambu Studio as named, colored parts;
          the STL is the single-color version.
        </p>
      )}

      {model && (
        <>
          <ul className={styles.checks}>
            {checks.map((c, i) => (
              <li key={i} data-ok={c.ok}>
                <span className={styles.mark} aria-hidden="true" />
                {c.text}
              </li>
            ))}
          </ul>
          <dl className={styles.facts}>
            <dt>Print size</dt>
            <dd>{fmt(size[0])} × {fmt(size[1])} × {fmt(size[2])} mm</dd>
            <dt>Scale</dt>
            <dd>1 : {Math.round(model.scale_denominator).toLocaleString()}</dd>
            <dt>Relief</dt>
            <dd>{Math.round(model.elevation_min_m)}–{Math.round(model.elevation_max_m)} m at {model.z_scale}×</dd>
            <dt>Parts</dt>
            <dd>{model.parts.map((p) => p.name + (p.count != null ? ` (${p.count})` : '')).join(', ')}</dd>
            <dt>Took</dt>
            <dd>{fmt(model.timings.total_s)} s</dd>
          </dl>
          <div className={styles.buttons}>
            <Button variant="primary" disabled={busy} onClick={() => onExport('3mf')}>
              Export 3MF · {nColors} {nColors === 1 ? 'color' : 'colors'}
            </Button>
            <Button disabled={busy} onClick={() => onExport('stl')}>
              Export STL · single color
            </Button>
          </div>
          {exportStatus && <p className={styles.status}>{exportStatus}</p>}
          <p className={styles.note}>
            In Bambu Studio, open the 3MF and choose to load it as one object with several parts,
            then assign a filament to each part.
          </p>
        </>
      )}
    </Section>
  );
}
