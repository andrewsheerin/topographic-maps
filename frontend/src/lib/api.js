/* fetch wrappers for the FastAPI backend. Relative paths, so the same build
   works in dev (Vite proxy) and when FastAPI serves dist/. Every error
   surfaces the backend's `detail` so the UI can say what happened. */

const JSON_HEADERS = { 'Content-Type': 'application/json' };

async function readError(res, fallback) {
  const data = await res.json().catch(() => null);
  const detail = data && (data.detail || data.message);
  return new Error(
    typeof detail === 'string' ? detail : `${fallback} (HTTP ${res.status}).`,
  );
}

async function getJson(url, fallback) {
  const res = await fetch(url);
  if (!res.ok) throw await readError(res, fallback);
  return res.json();
}

async function postJson(url, body, fallback) {
  const res = await fetch(url, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
  if (!res.ok) throw await readError(res, fallback);
  return res;
}

/** POST /api/generate -> job id. */
export async function startGenerate(body) {
  const res = await postJson('/api/generate', body, 'Could not start generating');
  return (await res.json()).job_id;
}

/** GET /api/jobs/{id} -> status (and the model summary when done). */
export function fetchJob(jobId) {
  return getJson(`/api/jobs/${jobId}`, 'Lost track of the job');
}

/** GET /api/jobs/{id}/mesh -> the viewer's binary payload. */
export async function fetchMesh(jobId) {
  const res = await fetch(`/api/jobs/${jobId}/mesh`);
  if (!res.ok) throw await readError(res, 'Could not load the model');
  return res.arrayBuffer();
}

/** POST /api/jobs/{id}/export -> { blob, filename, colorsUsed }. */
export async function exportModel(jobId, body) {
  const res = await postJson(`/api/jobs/${jobId}/export`, body, 'Export failed');
  const blob = await res.blob();
  const cd = res.headers.get('Content-Disposition') || '';
  const m = cd.match(/filename="([^"]+)"/);
  return {
    blob,
    filename: m ? m[1] : `topo-maps.${body.format}`,
    colorsUsed: Number(res.headers.get('X-Colors-Used') || 0),
  };
}

/** POST /api/upload-boundary (multipart) -> polygon GeoJSON geometry. */
export async function uploadBoundary(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch('/api/upload-boundary', { method: 'POST', body: formData });
  if (!res.ok) throw await readError(res, 'Boundary upload failed');
  return (await res.json()).polygon_geojson;
}

/** GET /api/places -> every matching place summary (TIGER county subdivisions). */
export function fetchPlaces({ state, q }) {
  const params = new URLSearchParams();
  if (state) params.set('state', state);
  if (q) params.set('q', q);
  return getJson(`/api/places?${params}`, 'Place search failed');
}

/** GET /api/places/{geoid} -> place with its polygon geometry. */
export function fetchPlaceDetail(geoid) {
  return getJson(`/api/places/${encodeURIComponent(geoid)}`, 'Place lookup failed');
}

/** GET /api/states/{abbr} -> state outline with its polygon geometry. */
export function fetchStateOutline(abbr) {
  return getJson(`/api/states/${encodeURIComponent(abbr)}`, 'State lookup failed');
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
