import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import TopBar from './components/TopBar/TopBar.jsx';
import MapStage from './components/MapStage/MapStage.jsx';
import ModelStage from './components/ModelStage/ModelStage.jsx';
import AreaSection from './components/panel/AreaSection.jsx';
import LayersSection from './components/panel/LayersSection.jsx';
import SizeSection from './components/panel/SizeSection.jsx';
import ColorsSection from './components/panel/ColorsSection.jsx';
import ExportSection from './components/panel/ExportSection.jsx';
import Button from './components/ui/Button.jsx';
import * as api from './lib/api.js';
import { squareAroundPoint } from './lib/geometry.js';
import { parseMeshPayload } from './lib/meshPayload.js';
import {
  BAND_PALETTES,
  DEFAULT_PART_COLORS,
  PART_KEYS,
  bandsComplete,
  colorsUsed,
  proposeBands,
  sortedBands,
} from './lib/colors.js';
import {
  DEFAULT_SETTINGS,
  EXTRUSION_LINE_WIDTH_MM,
  autoResolution,
  buildGenerateRequest,
  resolutionReadout,
} from './lib/settings.js';
import styles from './App.module.css';

const THEME_KEY = 'topo2stl-theme';

function useTheme() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem(THEME_KEY) || 'system';
    } catch {
      return 'system';
    }
  });
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'system') root.removeAttribute('data-theme');
    else root.setAttribute('data-theme', theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      /* private mode: fine */
    }
  }, [theme]);
  // The viewer and the map read token colours; re-render them when the OS
  // preference flips under "Auto".
  const [osDark, setOsDark] = useState(() => matchMedia('(prefers-color-scheme: dark)').matches);
  useEffect(() => {
    const mq = matchMedia('(prefers-color-scheme: dark)');
    const onChange = (e) => setOsDark(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);
  const effective = theme === 'system' ? (osDark ? 'dark' : 'light') : theme;
  return [theme, setTheme, effective];
}

export default function App() {
  const [theme, setTheme, effectiveTheme] = useTheme();
  const [stage, setStage] = useState('map');
  const [area, setArea] = useState(null);
  const [areaSource, setAreaSource] = useState(null);
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [colors, setColors] = useState({
    mode: 'feature',
    parts: DEFAULT_PART_COLORS,
    bands: [],
    visible: {},
  });
  const [bed, setBed] = useState(256);
  const [job, setJob] = useState(null); // { id, status, step, progress, detail, error, model }
  const [mesh, setMesh] = useState(null);
  const [notice, setNotice] = useState(null); // { tone: 'info'|'error'|'ok', text }
  const [exportStatus, setExportStatus] = useState('');
  const pollRef = useRef(null);

  /* ---------------- settings updaters ---------------- */

  const onDataset = useCallback((v) => setSettings((s) => ({ ...s, dataset: v })), []);
  const onSizing = useCallback(
    (key, v) => setSettings((s) => ({ ...s, sizing: { ...s.sizing, [key]: v } })),
    [],
  );
  const onResolution = useCallback(
    (key, v) => setSettings((s) => ({ ...s, resolution: { ...s.resolution, [key]: v } })),
    [],
  );
  const onLayer = useCallback(
    (layer, key, v) =>
      setSettings((s) => ({
        ...s,
        layers: { ...s.layers, [layer]: { ...s.layers[layer], [key]: v } },
      })),
    [],
  );
  const onRoadClass = useCallback(
    (key, field, v) =>
      setSettings((s) => ({
        ...s,
        layers: {
          ...s.layers,
          roads: {
            ...s.layers.roads,
            classes: { ...s.layers.roads.classes, [key]: { ...s.layers.roads.classes[key], [field]: v } },
          },
        },
      })),
    [],
  );
  const onColors = useCallback((patch) => setColors((c) => ({ ...c, ...patch })), []);

  // Auto detail keeps the (visible) fields in sync with the computation.
  const auto = useMemo(
    () => autoResolution(area, settings.dataset, settings.sizing.targetMaxMm),
    [area, settings.dataset, settings.sizing.targetMaxMm],
  );
  useEffect(() => {
    if (!settings.resolution.auto || !auto) return;
    const ds = String(auto.downsample);
    const us = String(auto.upsample);
    if (settings.resolution.downsample !== ds || settings.resolution.upsample !== us) {
      setSettings((s) => ({ ...s, resolution: { ...s.resolution, downsample: ds, upsample: us } }));
    }
  }, [settings.resolution, auto]);

  const readout = useMemo(() => resolutionReadout(area, settings), [area, settings]);
  const widthFloorMm = readout ? Math.max(readout.cellMm, EXTRUSION_LINE_WIDTH_MM) : null;

  /* ---------------- area ---------------- */

  const setAreaFrom = useCallback((feature, source) => {
    setArea(feature);
    setAreaSource(source);
    setNotice(null);
  }, []);
  const onAreaCreated = useCallback((f) => setAreaFrom(f, { label: 'Drawn shape' }), [setAreaFrom]);
  const onAreaEdited = useCallback(
    (f) => {
      setArea(f);
      setAreaSource((s) => s ?? { label: 'Drawn shape' });
    },
    [],
  );
  const onAreaDeleted = useCallback(() => setAreaFrom(null, null), [setAreaFrom]);
  const onPlaceSquare = useCallback(
    (lat, lng, sideKm) => {
      setAreaFrom(squareAroundPoint(lat, lng, sideKm), {
        label: `${sideKm} km square at ${lat.toFixed(4)}, ${lng.toFixed(4)}`,
      });
      setStage('map');
    },
    [setAreaFrom],
  );
  const onUpload = useCallback(
    async (file) => {
      try {
        const geometry = await api.uploadBoundary(file);
        setAreaFrom({ type: 'Feature', properties: {}, geometry }, { label: file.name });
        setStage('map');
      } catch (err) {
        setNotice({ tone: 'error', text: err.message });
      }
    },
    [setAreaFrom],
  );
  const onPickPlace = useCallback(
    async (place) => {
      try {
        const d = await api.fetchPlaceDetail(place.geoid);
        setAreaFrom({ type: 'Feature', properties: {}, geometry: d.geometry }, { label: `${d.name}, ${d.state}`, geoid: d.geoid });
        setStage('map');
      } catch (err) {
        setNotice({ tone: 'error', text: err.message });
      }
    },
    [setAreaFrom],
  );
  const onPickState = useCallback(
    async (abbr) => {
      try {
        const d = await api.fetchStateOutline(abbr);
        setAreaFrom({ type: 'Feature', properties: {}, geometry: d.geometry }, { label: `${d.name} (state outline)` });
        setStage('map');
      } catch (err) {
        setNotice({ tone: 'error', text: err.message });
      }
    },
    [setAreaFrom],
  );

  /* ---------------- generate ---------------- */

  const busy = job?.status === 'running' || job?.status === 'loading';

  const stopPolling = () => {
    if (pollRef.current) clearInterval(pollRef.current);
    pollRef.current = null;
  };
  useEffect(() => stopPolling, []);

  const onGenerate = useCallback(async () => {
    if (!area) {
      setNotice({ tone: 'info', text: 'Set an area first: draw one, pick a town, or upload a boundary.' });
      return;
    }
    setNotice(null);
    setExportStatus('');
    try {
      const id = await api.startGenerate(buildGenerateRequest(area, settings));
      setJob({ id, status: 'running', step: 'queued', progress: 0, detail: 'Starting…' });
      stopPolling();
      pollRef.current = setInterval(async () => {
        try {
          const j = await api.fetchJob(id);
          if (j.status === 'running') {
            setJob((prev) => ({ ...prev, ...j }));
            return;
          }
          stopPolling();
          if (j.status === 'error') {
            setJob({ id, status: 'error', error: j.error });
            setNotice({ tone: 'error', text: j.error });
            return;
          }
          setJob({ id, status: 'loading', progress: 1, detail: 'Loading the model into the viewer' , model: j.model });
          const buf = await api.fetchMesh(id);
          const parsed = parseMeshPayload(buf);
          setMesh(parsed);
          setJob({ id, status: 'done', progress: 1, model: j.model });
          setStage('model');
          // First model, or bands that can't drive a print yet: propose bands
          // from the model's own elevation range.
          setColors((c) =>
            bandsComplete(c.bands)
              ? c
              : { ...c, bands: proposeBands(j.model.elevation_min_m, j.model.elevation_max_m, BAND_PALETTES['Alpine']) },
          );
        } catch (err) {
          stopPolling();
          setJob({ id, status: 'error', error: err.message });
          setNotice({ tone: 'error', text: err.message });
        }
      }, 500);
    } catch (err) {
      setNotice({ tone: 'error', text: err.message });
    }
  }, [area, settings]);

  // Ctrl/Cmd + Enter generates.
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !busy) onGenerate();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onGenerate, busy]);

  /* ---------------- export ---------------- */

  const model = job?.status === 'done' ? job.model : null;
  const presentKeys = useMemo(() => (mesh ? mesh.parts.map((p) => p.key) : []), [mesh]);
  const nColors = mesh ? colorsUsed(colors, presentKeys) : 0;

  const onExport = useCallback(
    async (format) => {
      if (!job?.id || !model) return;
      if (format === '3mf' && colors.mode === 'elevation' && !bandsComplete(colors.bands)) {
        setNotice({ tone: 'error', text: 'Finish the elevation bands (a colour each, and an elevation for all but the top one) before exporting.' });
        return;
      }
      setExportStatus(`Writing the ${format.toUpperCase()}…`);
      try {
        // The STL is the single-colour print: terrain plus buildings; water,
        // roads and parks are the recesses already carved into the terrain.
        const include = PART_KEYS.filter(
          (k) =>
            presentKeys.includes(k) &&
            colors.visible[k] !== false &&
            (format === '3mf' || k === 'terrain' || k === 'buildings'),
        );
        const { blob, filename, colorsUsed: n } = await api.exportModel(job.id, {
          format,
          mode: colors.mode,
          colors: colors.parts,
          bands: sortedBands(colors.bands).map((b) => ({ upto_m: b.upto === '' ? null : Number(b.upto), color: b.color })),
          include,
        });
        api.downloadBlob(blob, filename);
        setExportStatus(
          format === '3mf'
            ? `Saved ${filename} · ${n} ${n === 1 ? 'colour' : 'colours'} · ${(blob.size / 1e6).toFixed(1)} MB`
            : `Saved ${filename} · ${(blob.size / 1e6).toFixed(1)} MB`,
        );
      } catch (err) {
        setExportStatus('');
        setNotice({ tone: 'error', text: err.message });
      }
    },
    [job, model, colors, presentKeys],
  );

  /* ---------------- render ---------------- */

  return (
    <div className={styles.app}>
      <TopBar stage={stage} onStage={setStage} hasModel={!!mesh} theme={theme} onTheme={setTheme} />
      <div className={styles.body}>
        <aside className={styles.panel}>
          <div className={styles.sections}>
            <AreaSection
              areaLabel={areaSource?.label ?? null}
              selectedGeoid={areaSource?.geoid ?? null}
              onUpload={onUpload}
              onPickPlace={onPickPlace}
              onPickState={onPickState}
              onPlaceSquare={onPlaceSquare}
              onClearArea={() => setAreaFrom(null, null)}
              onShowMap={() => setStage('map')}
            />
            <LayersSection layers={settings.layers} onLayer={onLayer} onRoadClass={onRoadClass} widthFloorMm={widthFloorMm} />
            <SizeSection settings={settings} readout={readout} onDataset={onDataset} onSizing={onSizing} onResolution={onResolution} />
            <ColorsSection colors={colors} presentKeys={presentKeys} model={model} onChange={onColors} nColors={nColors || (colors.mode === 'elevation' ? colors.bands.length : 1)} />
            <ExportSection model={model} nColors={nColors} bed={bed} busy={busy} onExport={onExport} exportStatus={exportStatus} />
          </div>

          <div className={styles.footer}>
            {notice && (
              <p className={styles.notice} data-tone={notice.tone} role="status">
                {notice.text}
              </p>
            )}
            {busy && (
              <div className={styles.progress} role="status" aria-live="polite">
                <div className={styles.progressBar}>
                  <div className={styles.progressFill} style={{ width: `${Math.round((job.progress || 0) * 100)}%` }} />
                </div>
                <span className={styles.progressText}>{job.detail || job.step}</span>
              </div>
            )}
            <Button variant="primary" className={styles.generate} onClick={onGenerate} disabled={busy} title="Ctrl+Enter">
              {busy ? 'Generating…' : mesh ? 'Generate again' : 'Generate model'}
            </Button>
          </div>
        </aside>

        <main className={styles.stage}>
          <div className={styles.stageLayer} hidden={stage !== 'map'}>
            <MapStage area={area} theme={effectiveTheme} onAreaCreated={onAreaCreated} onAreaEdited={onAreaEdited} onAreaDeleted={onAreaDeleted} />
            {!area && (
              <div className={styles.mapHint} role="note">
                <strong>Start with an area.</strong> Draw one with the tools at the top-left of the
                map, or pick a town or state in the panel. Then generate, and the model appears on a
                print bed, ready to recolour and export.
              </div>
            )}
          </div>
          <div className={styles.stageLayer} hidden={stage !== 'model'}>
            <ModelStage mesh={mesh} model={model} style={colors} theme={effectiveTheme} bed={bed} onBedChange={setBed} busy={busy} />
          </div>
        </main>
      </div>
    </div>
  );
}
