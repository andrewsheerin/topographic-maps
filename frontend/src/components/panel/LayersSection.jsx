import Field from '../ui/Field.jsx';
import Section from '../ui/Section.jsx';
import Switch from '../ui/Switch.jsx';
import { ROAD_CLASSES } from '../../lib/settings.js';
import styles from './LayersSection.module.css';

function Num({ id, value, onChange, step = 'any', min = '0', disabled = false }) {
  return (
    <input
      id={id}
      type="number"
      step={step}
      min={min}
      value={value}
      disabled={disabled}
      onChange={(e) => onChange(e.target.value)}
    />
  );
}

/**
 * Which OpenStreetMap features join the print, each as its own part, and
 * their print-millimetre dimensions. Off means no fetch for that layer.
 */
export default function LayersSection({ layers, onLayer, onRoadClass, widthFloorMm }) {
  const { water, roads, buildings, parks } = layers;
  const on = [water.enabled && 'water', roads.enabled && 'roads', buildings.enabled && 'buildings', parks.enabled && 'parks']
    .filter(Boolean)
    .join(', ');
  const floorHint =
    widthFloorMm != null ? `Widths below ${widthFloorMm.toFixed(2)} mm print at ${widthFloorMm.toFixed(2)} mm (one cell or one extrusion line).` : null;

  return (
    <Section step="2" title="Layers" summary={on || 'terrain only'}>
      <div className={styles.layer} data-on={water.enabled}>
        <Switch
          id="layer-water"
          label="Water"
          hint="Sea, lakes, streams and an ocean rim — one part, recessed and filled flush"
          checked={water.enabled}
          onChange={(v) => onLayer('water', 'enabled', v)}
        />
        {water.enabled && (
          <div className={styles.options}>
            <div className={styles.checks}>
              <label><input type="checkbox" checked={water.sea} onChange={(e) => onLayer('water', 'sea', e.target.checked)} /> Sea</label>
              <label><input type="checkbox" checked={water.lakes} onChange={(e) => onLayer('water', 'lakes', e.target.checked)} /> Lakes</label>
              <label><input type="checkbox" checked={water.streams} onChange={(e) => onLayer('water', 'streams', e.target.checked)} /> Streams</label>
              <label><input type="checkbox" checked={water.namedOnly} disabled={!water.streams} onChange={(e) => onLayer('water', 'namedOnly', e.target.checked)} /> Named only</label>
              <label><input type="checkbox" checked={water.rim} onChange={(e) => onLayer('water', 'rim', e.target.checked)} /> Ocean rim</label>
            </div>
            <div className={styles.grid}>
              <Field label="Sea level" htmlFor="seaLevel" unit="m" inline>
                <Num id="seaLevel" value={water.seaLevel} onChange={(v) => onLayer('water', 'seaLevel', v)} min="-100" />
              </Field>
              <Field label="Ocean rim" htmlFor="rimWidth" unit="mm" inline>
                <Num id="rimWidth" value={water.rimWidth} disabled={!water.rim} onChange={(v) => onLayer('water', 'rimWidth', v)} />
              </Field>
              <Field label="Recess" htmlFor="waterRecess" unit="mm" inline>
                <Num id="waterRecess" value={water.recess} onChange={(v) => onLayer('water', 'recess', v)} />
              </Field>
              <Field label="Stream depth" htmlFor="streamDepth" unit="mm" inline>
                <Num id="streamDepth" value={water.streamDepth} onChange={(v) => onLayer('water', 'streamDepth', v)} />
              </Field>
              <Field label="River / stream / brook width" htmlFor="riverWidth" hint={floorHint}>
                <div className={styles.three}>
                  <Num id="riverWidth" value={water.river} onChange={(v) => onLayer('water', 'river', v)} />
                  <Num id="streamWidth" value={water.stream} onChange={(v) => onLayer('water', 'stream', v)} />
                  <Num id="brookWidth" value={water.brook} onChange={(v) => onLayer('water', 'brook', v)} />
                </div>
              </Field>
            </div>
          </div>
        )}
      </div>

      <div className={styles.layer} data-on={roads.enabled}>
        <Switch
          id="layer-roads"
          label="Roads"
          hint="Carved by class; print widths in mm"
          checked={roads.enabled}
          onChange={(v) => onLayer('roads', 'enabled', v)}
        />
        {roads.enabled && (
          <div className={styles.options}>
            <ul className={styles.classes}>
              {ROAD_CLASSES.map((c) => (
                <li key={c.key}>
                  <label className={styles.classLabel}>
                    <input
                      type="checkbox"
                      checked={roads.classes[c.key].on}
                      onChange={(e) => onRoadClass(c.key, 'on', e.target.checked)}
                    />
                    {c.label}
                  </label>
                  <input
                    type="number"
                    step="any"
                    min="0"
                    aria-label={`${c.label} width (mm)`}
                    value={roads.classes[c.key].width}
                    disabled={!roads.classes[c.key].on}
                    onChange={(e) => onRoadClass(c.key, 'width', e.target.value)}
                  />
                </li>
              ))}
            </ul>
            <Field label="Depth" htmlFor="roadDepth" unit="mm" inline hint={floorHint}>
              <Num id="roadDepth" value={roads.depth} onChange={(v) => onLayer('roads', 'depth', v)} />
            </Field>
          </div>
        )}
      </div>

      <div className={styles.layer} data-on={buildings.enabled}>
        <Switch
          id="layer-buildings"
          label="Buildings"
          hint="Footprints with OSM heights, standing on the terrain"
          checked={buildings.enabled}
          onChange={(v) => onLayer('buildings', 'enabled', v)}
        />
        {buildings.enabled && (
          <div className={styles.options}>
            <div className={styles.grid}>
              <Field label="Height exaggeration" htmlFor="bScale" unit="×" inline>
                <Num id="bScale" value={buildings.heightScale} onChange={(v) => onLayer('buildings', 'heightScale', v)} min="0.1" />
              </Field>
              <Field label="Drop footprints under" htmlFor="bMin" unit="mm²" inline hint="A house is about 0.1 mm² on a 200 mm town print; 1 mm² keeps only the big ones.">
                <Num id="bMin" value={buildings.minFootprint} onChange={(v) => onLayer('buildings', 'minFootprint', v)} />
              </Field>
              <Field label="Minimum printed height" htmlFor="bMinH" unit="mm" inline hint="0 keeps true scale.">
                <Num id="bMinH" value={buildings.minHeight} onChange={(v) => onLayer('buildings', 'minHeight', v)} />
              </Field>
            </div>
          </div>
        )}
      </div>

      <div className={styles.layer} data-on={parks.enabled}>
        <Switch
          id="layer-parks"
          label="Parks and green space"
          hint="Parks, woods, golf courses, cemeteries — recessed and filled flush"
          checked={parks.enabled}
          onChange={(v) => onLayer('parks', 'enabled', v)}
        />
        {parks.enabled && (
          <div className={styles.options}>
            <Field label="Recess" htmlFor="parkRecess" unit="mm" inline>
              <Num id="parkRecess" value={parks.recess} onChange={(v) => onLayer('parks', 'recess', v)} />
            </Field>
          </div>
        )}
      </div>
    </Section>
  );
}
