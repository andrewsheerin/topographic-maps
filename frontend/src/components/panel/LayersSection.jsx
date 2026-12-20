import Button from '../ui/Button.jsx';
import Field from '../ui/Field.jsx';
import Section from '../ui/Section.jsx';
import Segmented from '../ui/Segmented.jsx';
import Switch from '../ui/Switch.jsx';
import { ROAD_CLASSES, ROAD_PRESETS } from '../../lib/settings.js';
import styles from './LayersSection.module.css';

const OCEAN_MODES = [
  { value: 'fill', label: 'Fill', title: 'Ocean prints as flat water out to the edges' },
  { value: 'cut', label: 'Cut away', title: 'Ocean is left out; the print follows the coast' },
];

// The small-feature thresholds (F-73): each shows when the layer it acts on
// is on. `needs` reads the layers.
const CLEANUP_FIELDS = [
  {
    key: 'minPatch',
    label: 'Smallest green patch',
    unit: 'mm²',
    title: 'Green patches under this area go back to terrain',
    needs: (l) => l.parks.enabled,
  },
  {
    key: 'minPond',
    label: 'Smallest pond',
    unit: 'mm²',
    title: 'Lakes and ponds under this area go back to terrain; the sea is never touched',
    needs: (l) => l.water.enabled && l.water.lakes,
  },
  {
    key: 'minStrip',
    label: 'Thinnest strip',
    unit: 'mm',
    title: 'A piece narrower than this goes only when it is also under its area minimum, so a long barrier beach stays and a short sliver goes',
    needs: (l) => l.parks.enabled || (l.water.enabled && l.water.lakes),
  },
  {
    key: 'fillGap',
    label: 'Fill gaps under',
    unit: 'mm',
    title: 'Gaps narrower than this between green patches are filled',
    needs: (l) => l.parks.enabled,
  },
];

function Num({ id, value, onChange, step = '0.1', min = '0', disabled = false }) {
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

/** The preset whose classes are exactly the ones on, or null. */
function activePreset(classes) {
  const on = ROAD_CLASSES.filter((c) => classes[c.key].on).map((c) => c.key);
  return Object.keys(ROAD_PRESETS).find(
    (p) => ROAD_PRESETS[p].length === on.length && ROAD_PRESETS[p].every((k) => on.includes(k)),
  ) ?? null;
}

/**
 * Which OpenStreetMap features join the print, each as its own part, and
 * their print-millimeter dimensions. Off means no fetch for that layer.
 * `isRect`: the area is a drawn rectangle, which gets the ocean's Fill /
 * Cut away choice instead of the outer rim. `cleanupAuto`: the thresholds
 * the Auto rule gives for the current area and print (settings.js).
 */
export default function LayersSection({ layers, isRect, cleanupAuto, onLayer, onRoadClass, onRoadPreset, widthFloorMm }) {
  const { water, roads, buildings, parks, cleanup } = layers;
  const on = [water.enabled && 'water', roads.enabled && 'roads', buildings.enabled && 'buildings', parks.enabled && 'parks']
    .filter(Boolean)
    .join(', ');
  const floorHint =
    widthFloorMm != null ? `Widths below ${widthFloorMm.toFixed(2)} mm print at ${widthFloorMm.toFixed(2)} mm (one cell or one extrusion line).` : null;
  // A drawn rectangle keeps its edges: the rim runs inside it, along the
  // coast, and only when the ocean is cut away.
  const rimApplies = !isRect || (water.sea && water.ocean === 'cut');
  const preset = activePreset(roads.classes);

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
              <label title={rimApplies ? undefined : 'A drawn rectangle gets a rim only when the ocean is cut away'}>
                <input type="checkbox" checked={water.rim} disabled={!rimApplies} onChange={(e) => onLayer('water', 'rim', e.target.checked)} /> Ocean rim
              </label>
            </div>
            {isRect && water.sea && (
              <div className={styles.ocean}>
                <div className={styles.oceanRow}>
                  <span className={styles.oceanLabel}>Ocean in the rectangle</span>
                  <Segmented
                    value={water.ocean}
                    options={OCEAN_MODES}
                    onChange={(v) => onLayer('water', 'ocean', v)}
                    ariaLabel="Ocean in the rectangle"
                    size="sm"
                  />
                </div>
                <p className={styles.hint}>
                  {water.ocean === 'fill'
                    ? 'Every ocean cell prints as flat water at the sea surface, out to the edges: a solid slab.'
                    : 'Ocean cells are not printed, so the print follows the coast inside the rectangle. The rim, if on, runs along that coast.'}
                </p>
              </div>
            )}
            <div className={styles.grid}>
              <Field label="Sea level" htmlFor="seaLevel" unit="m" inline>
                <Num id="seaLevel" value={water.seaLevel} onChange={(v) => onLayer('water', 'seaLevel', v)} min="-100" />
              </Field>
              <Field label="Ocean rim" htmlFor="rimWidth" unit="mm" inline>
                <Num id="rimWidth" value={water.rimWidth} disabled={!water.rim || !rimApplies} onChange={(v) => onLayer('water', 'rimWidth', v)} />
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
            <div className={styles.presets} role="group" aria-label="Road presets">
              <Button size="sm" variant="ghost" aria-pressed={preset === 'all'} onClick={() => onRoadPreset('all')}>
                All roads
              </Button>
              <Button size="sm" variant="ghost" aria-pressed={preset === 'major'} onClick={() => onRoadPreset('major')}>
                Major roads
              </Button>
            </div>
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
                    step="0.1"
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
          hint="Parks, nature reserves and protected land, golf courses, cemeteries — recessed and filled flush"
          checked={parks.enabled}
          onChange={(v) => onLayer('parks', 'enabled', v)}
        />
        {parks.enabled && (
          <div className={styles.options}>
            <div className={styles.checks}>
              <label title="Forests and woods as OpenStreetMap traces them, in scattered pieces wherever someone drew trees">
                <input type="checkbox" checked={parks.woods} onChange={(e) => onLayer('parks', 'woods', e.target.checked)} /> Woods
              </label>
            </div>
            <Field label="Recess" htmlFor="parkRecess" unit="mm" inline>
              <Num id="parkRecess" value={parks.recess} onChange={(v) => onLayer('parks', 'recess', v)} />
            </Field>
          </div>
        )}
      </div>

      {CLEANUP_FIELDS.some((f) => f.needs(layers)) && (
        <div className={styles.layer} data-on="true">
          <div className={styles.groupHead}>
            <span className={styles.groupLabel}>Small features</span>
            <span className={styles.hint}>
              Patches, ponds and strips too small to print well go back to terrain. Auto sets each from the print size; type a value instead, or 0 to turn one off.
            </span>
          </div>
          <div className={styles.options}>
            {CLEANUP_FIELDS.filter((f) => f.needs(layers)).map((f) => {
              const isAuto = cleanup[f.key] === 'auto';
              const autoValue = cleanupAuto ? String(cleanupAuto[f.key]) : '';
              return (
                <div key={f.key} className={styles.cleanRow} title={f.title}>
                  <label className={styles.cleanLabel} htmlFor={`clean-${f.key}`}>{f.label}</label>
                  <label className={styles.autoCheck}>
                    <input
                      type="checkbox"
                      checked={isAuto}
                      onChange={(e) => onLayer('cleanup', f.key, e.target.checked ? 'auto' : autoValue)}
                    />
                    Auto
                  </label>
                  <div className={styles.cleanControl}>
                    <Num id={`clean-${f.key}`} value={isAuto ? autoValue : cleanup[f.key]} disabled={isAuto} onChange={(v) => onLayer('cleanup', f.key, v)} />
                    <span className={styles.unit}>{f.unit}</span>
                  </div>
                </div>
              );
            })}
            <div className={styles.checks}>
              <label title="A park or pond with a name in OpenStreetMap stays whenever it is at least three extrusion lines square (1.59 mm²), even under the minimums above">
                <input type="checkbox" checked={cleanup.keepNamed !== false} onChange={(e) => onLayer('cleanup', 'keepNamed', e.target.checked)} /> Keep named features
              </label>
            </div>
          </div>
        </div>
      )}
    </Section>
  );
}
