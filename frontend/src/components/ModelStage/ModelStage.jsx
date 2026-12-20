import { useEffect, useRef } from 'react';

import Button from '../ui/Button.jsx';
import Segmented from '../ui/Segmented.jsx';
import { bedFit } from '../../lib/bed.js';
import { PART_LABELS, colorsUsed, sortedBands } from '../../lib/colors.js';
import { Viewer } from './viewer.js';
import styles from './ModelStage.module.css';

const BEDS = [
  { value: 256, label: '256 mm' },
  { value: 180, label: '180 mm' },
];

function fmt(n, digits = 1) {
  return Number(n).toFixed(digits);
}

/**
 * The 3D stage: the generated model on a print bed. Presentational — it
 * gets the parsed mesh, the model summary and the color style, and owns
 * only the three.js viewer instance.
 */
export default function ModelStage({ mesh, model, style, bed, onBedChange, busy }) {
  const hostRef = useRef(null);
  const viewerRef = useRef(null);

  useEffect(() => {
    const viewer = new Viewer(hostRef.current);
    viewerRef.current = viewer;
    return () => {
      viewer.dispose();
      viewerRef.current = null;
    };
  }, []);

  useEffect(() => {
    viewerRef.current?.setModel(mesh);
    if (mesh) viewerRef.current?.setStyle(style);
  }, [mesh]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (mesh) viewerRef.current?.setStyle(style);
  }, [style, mesh]);

  useEffect(() => {
    viewerRef.current?.setBed(bed);
  }, [bed]);

  const presentKeys = mesh ? mesh.parts.map((p) => p.key) : [];
  const nColors = mesh ? colorsUsed(style, presentKeys) : 0;
  const size = model?.size_mm;
  const fit = size ? bedFit(size, bed, nColors) : null;

  return (
    <div className={styles.stage}>
      <div ref={hostRef} className={styles.canvas} aria-label="3D model viewer" />

      {!mesh && !busy && (
        <div className={styles.empty}>
          <Mountains />
          <h2>No model yet</h2>
          <p>
            Pick an area on the map, choose your layers and size, then generate. The model
            appears here on the print bed, ready to recolor and export.
          </p>
        </div>
      )}

      {mesh && model && (
        <>
          <div className={styles.infoBar}>
            <Stat label="Print size" value={`${fmt(size[0])} × ${fmt(size[1])} × ${fmt(size[2])} mm`} />
            <Stat label="Scale" value={`1 : ${Math.round(model.scale_denominator).toLocaleString()}`} />
            <Stat label="Cell" value={`${fmt(model.cell_mm, 2)} mm`} />
            <Stat label="Triangles" value={model.triangles.toLocaleString()} />
            <Stat
              label="Colors"
              value={`${nColors} ${nColors === 1 ? 'filament' : 'filaments'}`}
            />
            <Stat
              label="Bed"
              value={fit.fits ? 'fits' : fit.modelFits ? 'no room for the prime tower' : 'too large'}
              tone={fit.fits ? 'ok' : 'warn'}
            />
          </div>

          <div className={styles.legend}>
            <Legend style={style} presentKeys={presentKeys} model={model} />
          </div>

          <div className={styles.controls}>
            <Segmented
              value={bed}
              options={BEDS}
              onChange={onBedChange}
              ariaLabel="Print bed size"
              size="sm"
            />
            <Button size="sm" onClick={() => viewerRef.current?.resetView()}>
              Reset view
            </Button>
          </div>

          <p className={styles.attribution}>{model.attribution.join(' · ')}</p>
        </>
      )}
    </div>
  );
}

function Stat({ label, value, tone }) {
  return (
    <div className={styles.stat} data-tone={tone}>
      <span className={styles.statLabel}>{label}</span>
      <span className={styles.statValue}>{value}</span>
    </div>
  );
}

function Legend({ style, presentKeys, model }) {
  const rows = [];
  presentKeys.forEach((key) => {
    if (style.visible?.[key] === false) return;
    if (key === 'terrain' && style.mode === 'elevation') {
      const bands = sortedBands(style.bands);
      bands.forEach((b, i) => {
        const lo = i === 0 ? `${Math.round(model.elevation_min_m)} m` : `${bands[i - 1].upto} m`;
        const hi = b.upto === '' ? 'up' : `${b.upto} m`;
        rows.push({ color: b.color, label: `${lo} – ${hi}` });
      });
    } else {
      const part = model.parts.find((p) => p.key === key);
      const extra = part?.count != null ? ` · ${part.count}` : '';
      rows.push({ color: style.parts[key], label: `${PART_LABELS[key]}${extra}` });
    }
  });
  return (
    <ul className={styles.legendList}>
      {rows.map((r, i) => (
        <li key={i}>
          <span className={styles.swatch} style={{ background: r.color }} />
          <span>{r.label}</span>
        </li>
      ))}
    </ul>
  );
}

function Mountains() {
  return (
    <svg className={styles.mountains} viewBox="0 0 320 120" aria-hidden="true">
      <path
        d="M0 110 L60 50 L95 80 L140 22 L185 70 L215 48 L260 95 L290 70 L320 110 Z"
        fill="currentColor"
        opacity="0.18"
      />
      <path d="M0 110 L60 50 L95 80 L140 22 L185 70 L215 48 L260 95 L290 70 L320 110" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
      <path d="M128 38 L140 22 L152 38" fill="none" stroke="currentColor" strokeWidth="2" opacity="0.6" />
    </svg>
  );
}
