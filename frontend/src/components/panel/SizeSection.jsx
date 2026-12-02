import Field from '../ui/Field.jsx';
import Section from '../ui/Section.jsx';
import Switch from '../ui/Switch.jsx';
import { DATASETS } from '../../lib/settings.js';
import styles from './SizeSection.module.css';

function formatTriangles(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}k`;
  return String(Math.round(n));
}

/** Elevation source, print size, vertical exaggeration, base, edges, detail. */
export default function SizeSection({ settings, readout, onDataset, onSizing, onResolution }) {
  const { sizing, resolution } = settings;
  const dims =
    sizing.cleanEdges && sizing.clipShape === 'square'
      ? `${sizing.clipSide || '?'} mm square`
      : sizing.cleanEdges && sizing.clipShape === 'custom'
        ? `${sizing.clipWidth || '?'} × ${sizing.clipHeight || '?'} mm`
        : `${sizing.targetMaxMm} mm`;
  const dimsGovern = sizing.cleanEdges && sizing.clipShape !== 'largest';

  return (
    <Section step="3" title="Size and detail" summary={`${dims} · ${sizing.zScale}× relief`}>
      <Field label="Elevation data" htmlFor="dataset">
        <select id="dataset" value={settings.dataset} onChange={(e) => onDataset(e.target.value)}>
          {DATASETS.map((d) => (
            <option key={d.value} value={d.value}>
              {d.label} — {d.note}
            </option>
          ))}
        </select>
      </Field>

      <div className={styles.two}>
        <Field label="Longest side" htmlFor="targetMaxMm" unit="mm">
          <input
            id="targetMaxMm"
            type="number"
            min="10"
            step="1"
            value={sizing.targetMaxMm}
            disabled={dimsGovern}
            onChange={(e) => onSizing('targetMaxMm', e.target.value)}
          />
        </Field>
        <Field label="Vertical exaggeration" htmlFor="zScale" unit="×">
          <input
            id="zScale"
            type="number"
            min="0.1"
            step="0.1"
            value={sizing.zScale}
            onChange={(e) => onSizing('zScale', e.target.value)}
          />
        </Field>
      </div>

      <Field label="Base thickness" htmlFor="baseMm" unit="mm" inline>
        <input
          id="baseMm"
          type="number"
          min="0.5"
          step="0.5"
          value={sizing.baseMm}
          onChange={(e) => onSizing('baseMm', e.target.value)}
        />
      </Field>

      <Switch
        id="cleanEdges"
        label="Straight edges"
        hint="Clip to a clean rectangle inside the area"
        checked={sizing.cleanEdges}
        onChange={(v) => onSizing('cleanEdges', v)}
      />
      {sizing.cleanEdges && (
        <div className={styles.clip}>
          <select
            value={sizing.clipShape}
            aria-label="Clip shape"
            onChange={(e) => onSizing('clipShape', e.target.value)}
          >
            <option value="largest">Largest rectangle that fits</option>
            <option value="square">Exact square</option>
            <option value="custom">Exact width × height</option>
          </select>
          {sizing.clipShape === 'square' && (
            <Field label="Side" htmlFor="clipSide" unit="mm" inline>
              <input id="clipSide" type="number" min="1" value={sizing.clipSide} onChange={(e) => onSizing('clipSide', e.target.value)} />
            </Field>
          )}
          {sizing.clipShape === 'custom' && (
            <div className={styles.two}>
              <Field label="Width" htmlFor="clipW" unit="mm">
                <input id="clipW" type="number" min="1" value={sizing.clipWidth} onChange={(e) => onSizing('clipWidth', e.target.value)} />
              </Field>
              <Field label="Height" htmlFor="clipH" unit="mm">
                <input id="clipH" type="number" min="1" value={sizing.clipHeight} onChange={(e) => onSizing('clipHeight', e.target.value)} />
              </Field>
            </div>
          )}
          {dimsGovern && (
            <p className={styles.note}>These dimensions set the printed size; the longest side above is ignored.</p>
          )}
        </div>
      )}

      <Switch
        id="autoRes"
        label="Auto detail"
        hint="Cells near one extrusion line (0.42 mm)"
        checked={resolution.auto}
        onChange={(v) => onResolution('auto', v)}
      />
      <div className={styles.two}>
        <Field label="Coarsen" htmlFor="downsample" unit="×">
          <input id="downsample" type="number" min="1" max="20" value={resolution.downsample} disabled={resolution.auto} onChange={(e) => onResolution('downsample', e.target.value)} />
        </Field>
        <Field label="Refine" htmlFor="upsample" unit="×">
          <input id="upsample" type="number" min="1" max="4" value={resolution.upsample} disabled={resolution.auto} onChange={(e) => onResolution('upsample', e.target.value)} />
        </Field>
      </div>
      {readout && (
        <p className={styles.readout}>
          ≈ {readout.cellMm.toFixed(2)} mm per cell · ≈ {formatTriangles(readout.triangles)} triangles
          {readout.triangles > 6e6 && <span className={styles.warn}> · heavy; coarsen or shrink the area</span>}
        </p>
      )}
    </Section>
  );
}
