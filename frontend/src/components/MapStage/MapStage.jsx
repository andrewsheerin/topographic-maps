import { useEffect, useRef } from 'react';
import L from 'leaflet';
import 'leaflet-draw';
import '../../lib/leafletDrawFix.js';
import '../../lib/leafletSquare.js';
import { circleToPolygonFeature } from '../../lib/geometry.js';

import styles from './MapStage.module.css';

// A drawn shape -> the polygon GeoJSON Feature the backend expects.
function shapeToPolygonFeature(layer) {
  return layer instanceof L.Circle ? circleToPolygonFeature(layer) : layer.toGeoJSON();
}

function cssColor(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/**
 * The map stage: an imperative Leaflet map with draw tools. Driven by the
 * `area` prop (a polygon Feature or null); user edits come back through the
 * callbacks so React stays the source of truth.
 */
export default function MapStage({ area, theme, onAreaCreated, onAreaEdited, onAreaDeleted }) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const drawnItemsRef = useRef(null);
  const lastSyncedRef = useRef(null);
  const cbRef = useRef({});
  cbRef.current = { onAreaCreated, onAreaEdited, onAreaDeleted };

  useEffect(() => {
    const map = L.map(containerRef.current, { center: [41.5, -71.35], zoom: 11, zoomControl: true });
    mapRef.current = map;

    const openTopo = L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', {
      maxZoom: 17,
      attribution:
        'Map data © OpenStreetMap contributors, SRTM · Style © OpenTopoMap (CC-BY-SA)',
    });
    const esriTopo = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
      { maxZoom: 19, attribution: 'Tiles © Esri — Esri, USGS, NOAA' },
    );
    const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '© OpenStreetMap contributors',
    });
    const hillshade = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/Elevation/World_Hillshade/MapServer/tile/{z}/{y}/{x}',
      { maxZoom: 19, opacity: 0.6, attribution: 'Hillshade © Esri' },
    );
    openTopo.addTo(map);
    hillshade.addTo(map);
    L.control
      .layers(
        { 'Topo (OpenTopoMap)': openTopo, 'Topo (Esri)': esriTopo, 'Streets (OSM)': osm },
        { Hillshade: hillshade },
        { collapsed: true, position: 'topright' },
      )
      .addTo(map);

    const drawnItems = new L.FeatureGroup();
    drawnItemsRef.current = drawnItems;
    map.addLayer(drawnItems);

    const accent = cssColor('--color-accent');
    const shapeOptions = { color: accent, weight: 2, fillOpacity: 0.08 };
    const drawControl = new L.Control.Draw({
      position: 'topleft',
      draw: {
        polygon: { allowIntersection: false, showArea: true, shapeOptions },
        rectangle: { showArea: true, metric: true, shapeOptions },
        square: { showArea: true, metric: true, shapeOptions },
        circle: { showRadius: true, metric: true, shapeOptions },
        polyline: false,
        marker: false,
        circlemarker: false,
      },
      edit: { featureGroup: drawnItems },
    });
    map.addControl(drawControl);

    map.on(L.Draw.Event.CREATED, (event) => {
      drawnItems.clearLayers();
      drawnItems.addLayer(event.layer);
      const feature = shapeToPolygonFeature(event.layer);
      lastSyncedRef.current = feature;
      cbRef.current.onAreaCreated(feature);
    });
    map.on(L.Draw.Event.EDITED, () => {
      const layers = drawnItems.getLayers();
      if (layers.length > 0) {
        const feature = shapeToPolygonFeature(layers[0]);
        lastSyncedRef.current = feature;
        cbRef.current.onAreaEdited(feature);
      }
    });
    map.on(L.Draw.Event.DELETED, () => {
      lastSyncedRef.current = null;
      cbRef.current.onAreaDeleted();
    });

    const sizeTimer = setTimeout(() => map.invalidateSize(), 0);
    return () => {
      clearTimeout(sizeTimer);
      map.remove();
      mapRef.current = null;
      drawnItemsRef.current = null;
    };
  }, []);

  // The stage is hidden while the model shows; Leaflet needs a nudge when it
  // comes back.
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return undefined;
    const t = setTimeout(() => map.invalidateSize(), 50);
    return () => clearTimeout(t);
  });

  useEffect(() => {
    const map = mapRef.current;
    const drawnItems = drawnItemsRef.current;
    if (!map || !drawnItems) return;
    if (lastSyncedRef.current === area) return;
    drawnItems.clearLayers();
    if (!area) return;
    const layer = L.geoJSON(area, {
      style: { color: cssColor('--color-accent'), weight: 2, fillOpacity: 0.08 },
    }).getLayers()[0];
    if (!layer) return;
    drawnItems.addLayer(layer);
    lastSyncedRef.current = area;
    const bounds = layer.getBounds && layer.getBounds();
    if (bounds && bounds.isValid()) map.fitBounds(bounds.pad(0.2));
  }, [area]);

  useEffect(() => {
    const drawnItems = drawnItemsRef.current;
    if (!drawnItems) return;
    const accent = cssColor('--color-accent');
    drawnItems.eachLayer((l) => l.setStyle && l.setStyle({ color: accent }));
  }, [theme]);

  return <div ref={containerRef} className={styles.map} />;
}
