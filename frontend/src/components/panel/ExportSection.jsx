import Button from '../ui/Button.jsx';
import Section from '../ui/Section.jsx';
import styles from './ExportSection.module.css';

function fmt(n, d = 1) {
  return Number(n).toFixed(d);
}

/**
 * Export the generated model: a multicolour 3MF (named parts, one filament
 * each) or a single-colour STL (terrain + buildings; water and roads are the
 * recesses). Also the model's print check.
 */
export default function ExportSection({ model, nColors, bed, busy, onExport, exportStatus }) {
  const size = model?.size_mm;
  const fits = size ? size[0] <= bed && size[1] <= bed : null;
  const checks = model
    ? [
        { ok: fits, text: fits ? `Fits the ${bed} mm bed` : `Larger than the ${bed} mm bed — shrink the longest side` },
        { ok: model.triangles < 8e6, text: `${model.triangles.toLocaleString()} triangles${model.triangles >= 8e6 ? ' — heavy for the slicer, consider coarsening' : ''}` },
        { ok: nColors <= 4, text: `${nColors} ${nColors === 1 ? 'filament' : 'filaments'}${nColors > 4 ? ' — more than one AMS holds' : ''}` },
        { ok: size[2] >= 1.5, text: `${fmt(size[2])} mm tall${size[2] < 1.5 ? ' — raise the exaggeration or the base' : ''}` },
      ]
    : [];

  return (
    <Section step="5" title="Export" summary={model ? `${fmt(size[0])} × ${fmt(size[1])} mm` : 'generate first'}>
      {!model && (
        <p className={styles.note}>
          Generate a model to export it. The 3MF opens in Bambu Studio as named, coloured parts;
          the STL is the single-colour version.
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
              Export 3MF · {nColors} {nColors === 1 ? 'colour' : 'colours'}
            </Button>
            <Button disabled={busy} onClick={() => onExport('stl')}>
              Export STL · single colour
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
