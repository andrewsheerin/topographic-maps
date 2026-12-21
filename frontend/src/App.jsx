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
import { isLatLonRectangle, squareAroundPoint } from './lib/geometry.js';
import { parseMeshPayload } from './lib/meshPayload.js';
import {
  BAND_PALETTES,
  DEFAULT_COLORS,
  PART_KEYS,
  bandsComplete,
  colorsUsed,
  proposeBands,
  sortedBands,
} from './lib/colors.js';
import {
  DEFAULT_SETTINGS,
  EXTRUSION_LINE_WIDTH_MM,
  autoCleanup,
  autoResolution,
  buildGenerateRequest,
  resolutionReadout,
  withRoadPreset,
} from './lib/settings.js';
import { parseSettingsFile, settingsFile, settingsFileName } from './lib/settingsFile.js';
import styles from './App.module.css';

export default function App() {
  const [stage, setStage] = useState('map');
  const [area, setArea] = useState(null);
  const [areaSource, setAreaSource] = useState(null);
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [colors, setColors] = useState(DEFAULT_COLORS);
  const [bed, setBed] = useState(256);
  const [job, setJob] = useState(null); // { id, status, step, progress, detail, error, model, area }
  const [mesh, setMesh] = useState(null);
  const [notice, setNotice] = useState(null); // { tone: 'info'|'error'|'ok', text }
  const [exportStatus, setExportStatus] = useState('');
  const pollRef = useRef(null);
  const fileRef = useRef(null);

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
  const onRoadPreset = useCallback((preset) => setSettings((s) => withRoadPreset(s, preset)), []);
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
  // The small-feature thresholds Auto gives for this area and print (F-73).
  const cleanupAuto = useMemo(() => autoCleanup(area, settings), [area, settings]);
  const isRect = useMemo(() => !!area && isLatLonRectangle(area), [area]);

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

  /* ---------------- settings file ---------------- */

  const onSaveSettings = useCallback(() => {
    const data = settingsFile({ area, areaSource, settings, colors });
    const name = settingsFileName(areaSource);
    api.downloadBlob(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }), name);
    setNotice({ tone: 'ok', text: `Saved ${name}: the area, the layers, the size and the colors.` });
  }, [area, areaSource, settings, colors]);

  const onLoadSettings = useCallback(
    async (file) => {
      try {
        const loaded = parseSettingsFile(await file.text());
        setSettings(loaded.settings);
        setColors(loaded.colors);
        if (loaded.area) {
          setArea(loaded.area);
          setAreaSource(loaded.areaSource);
          setStage('map');
        }
        setNotice({ tone: 'ok', text: `Loaded ${file.name}. Generate to rebuild the model.` });
      } catch (err) {
        setNotice({ tone: 'error', text: err.message });
      }
    },
    [],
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
      setJob({ id, status: 'running', step: 'queued', progress: 0, detail: 'Starting…', area });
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
            setJob({ id, status: 'error', error: j.error, area });
            setNotice({ tone: 'error', text: j.error });
            return;
          }
          setJob({ id, status: 'loading', progress: 1, detail: 'Loading the model into the viewer', model: j.model, area });
          const buf = await api.fetchMesh(id);
          const parsed = parseMeshPayload(buf);
          setMesh(parsed);
          setJob({ id, status: 'done', progress: 1, model: j.model, area });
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
          setJob({ id, status: 'error', error: err.message, area });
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
  // The relief readout only trusts a model made for the area now shown.
  const modelForArea = model && job.area === area ? model : null;
  const presentKeys = useMemo(() => (mesh ? mesh.parts.map((p) => p.key) : []), [mesh]);
  const nColors = mesh ? colorsUsed(colors, presentKeys) : 0;

  const onExport = useCallback(
    async (format) => {
      if (!job?.id || !model) return;
      if (format === '3mf' && colors.mode === 'elevation' && !bandsComplete(colors.bands)) {
        setNotice({ tone: 'error', text: 'Finish the elevation bands (a color each, and an elevation for all but the top one) before exporting.' });
        return;
      }
      setExportStatus(`Writing the ${format.toUpperCase()}…`);
      try {
        // The STL is the single-color print: terrain plus buildings; water,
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
            ? `Saved ${filename} · ${n} ${n === 1 ? 'color' : 'colors'} · ${(blob.size / 1e6).toFixed(1)} MB`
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
      <TopBar stage={stage} onStage={setStage} />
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
            <LayersSection layers={settings.layers} isRect={isRect} cleanupAuto={cleanupAuto} onLayer={onLayer} onRoadClass={onRoadClass} onRoadPreset={onRoadPreset} widthFloorMm={widthFloorMm} />
            <SizeSection settings={settings} readout={readout} model={modelForArea} isRect={isRect} onDataset={onDataset} onSizing={onSizing} onResolution={onResolution} />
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
            <div className={styles.fileRow}>
              <Button size="sm" variant="ghost" onClick={onSaveSettings} title="Download the area and every setting as a small JSON file">
                Save settings
              </Button>
              <Button size="sm" variant="ghost" onClick={() => fileRef.current?.click()} title="Load a saved settings file">
                Load settings…
              </Button>
              <input
                ref={fileRef}
                type="file"
                accept=".json,application/json"
                hidden
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) onLoadSettings(file);
                  e.target.value = '';
                }}
              />
            </div>
            <Button variant="primary" className={styles.generate} onClick={onGenerate} disabled={busy} title="Ctrl+Enter">
              {busy ? 'Generating…' : mesh ? 'Generate again' : 'Generate model'}
            </Button>
          </div>
        </aside>

        <main className={styles.stage}>
          <div className={styles.stageLayer} hidden={stage !== 'map'}>
            <MapStage area={area} onAreaCreated={onAreaCreated} onAreaEdited={onAreaEdited} onAreaDeleted={onAreaDeleted} />
            {!area && (
              <div className={styles.mapHint} role="note">
                <strong>Start with an area.</strong> Draw one with the tools at the top-left of the
                map, or pick a town or state in the panel. Then generate, and the model appears on a
                print bed, ready to recolor and export.
              </div>
            )}
          </div>
          <div className={styles.stageLayer} hidden={stage !== 'model'}>
            <ModelStage mesh={mesh} model={model} style={colors} bed={bed} onBedChange={setBed} busy={busy} />
          </div>
        </main>
      </div>
    </div>
  );
}
