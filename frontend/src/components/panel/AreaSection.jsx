import { useState } from 'react';

import Button from '../ui/Button.jsx';
import Field from '../ui/Field.jsx';
import Section from '../ui/Section.jsx';
import Segmented from '../ui/Segmented.jsx';
import PlacePicker from './PlacePicker.jsx';
import styles from './AreaSection.module.css';

const MODES = [
  { value: 'draw', label: 'Draw' },
  { value: 'place', label: 'Town or state' },
  { value: 'upload', label: 'Upload' },
];

// "lat, lon" text + side text -> {lat, lng, sideKm}, or null if not valid.
function parseSquareForm(centerText, sideText) {
  const parts = centerText.split(',');
  if (parts.length !== 2) return null;
  const lat = Number(parts[0].trim());
  const lng = Number(parts[1].trim());
  const sideKm = Number(sideText);
  if (![lat, lng, sideKm].every(Number.isFinite)) return null;
  if (lat < -90 || lat > 90 || lng < -180 || lng > 180 || sideKm <= 0) return null;
  return { lat, lng, sideKm };
}

export default function AreaSection({
  areaLabel,
  selectedGeoid,
  onUpload,
  onPickPlace,
  onPickState,
  onPlaceSquare,
  onClearArea,
  onShowMap,
}) {
  const [mode, setMode] = useState('draw');
  const [squareCenter, setSquareCenter] = useState('');
  const [squareSide, setSquareSide] = useState('');
  const square = parseSquareForm(squareCenter, squareSide);

  const handleFile = (e) => {
    const file = e.target.files?.[0];
    if (file) onUpload(file);
    e.target.value = '';
  };

  return (
    <Section step="1" title="Area" summary={areaLabel || 'none yet'}>
      <Segmented value={mode} options={MODES} onChange={setMode} ariaLabel="Area source" />

      {mode === 'draw' && (
        <>
          <p className={styles.hint}>
            Use the tools at the top-left of the map to draw a polygon, rectangle, square or
            circle. Shapes stay editable. Or place an exact square around a point:
          </p>
          <Field label="Centre (lat, lon)" htmlFor="squareCenter">
            <input
              id="squareCenter"
              type="text"
              placeholder="41.49, -71.31"
              value={squareCenter}
              onChange={(e) => setSquareCenter(e.target.value)}
            />
          </Field>
          <div className={styles.row}>
            <Field label="Side" htmlFor="squareSide" unit="km">
              <input
                id="squareSide"
                type="number"
                min="0"
                step="0.1"
                value={squareSide}
                onChange={(e) => setSquareSide(e.target.value)}
              />
            </Field>
            <Button
              disabled={!square}
              onClick={() => onPlaceSquare(square.lat, square.lng, square.sideKm)}
            >
              Place square
            </Button>
          </div>
        </>
      )}

      {mode === 'upload' && (
        <>
          <label className={styles.file}>
            <input type="file" accept=".zip,.geojson,.json" onChange={handleFile} />
            <span className={styles.fileBtn}>Choose a boundary file…</span>
          </label>
          <p className={styles.hint}>
            A zipped shapefile (.zip with its .prj) or GeoJSON (.geojson / .json, WGS84).
          </p>
        </>
      )}

      {mode === 'place' && (
        <PlacePicker onPick={onPickPlace} onPickState={onPickState} selectedGeoid={selectedGeoid} />
      )}

      {areaLabel && (
        <div className={styles.current}>
          <span className={styles.currentLabel}>
            <strong>{areaLabel}</strong>
          </span>
          <div className={styles.currentActions}>
            <Button size="sm" variant="ghost" onClick={onShowMap}>
              Show on map
            </Button>
            <Button size="sm" variant="ghost" onClick={onClearArea}>
              Clear
            </Button>
          </div>
        </div>
      )}
    </Section>
  );
}
