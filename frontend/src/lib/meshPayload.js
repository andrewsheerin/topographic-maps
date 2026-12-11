/* Parse the backend's binary mesh payload (core/viewer.py):
   b"TOPO" | uint32 header length | header JSON (padded to 4) | buffers.
   Returns { meta, parts: [{ key, name, positions, indices, cellMean, nTopFaces }] }
   with typed-array views straight into the buffer: no copies. */

const MAGIC = 'TOPO';

export function parseMeshPayload(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (magic !== MAGIC) throw new Error('Not a Topo Maps mesh payload.');
  const headerLen = new DataView(arrayBuffer).getUint32(4, true);
  const headerText = new TextDecoder().decode(bytes.subarray(8, 8 + headerLen));
  const header = JSON.parse(headerText.replace(/\0+$/, ''));
  const base = 8 + headerLen;

  const view = (entry, Type) =>
    new Type(arrayBuffer, base + entry.offset, Math.floor(entry.length / Type.BYTES_PER_ELEMENT));

  const parts = header.parts.map((p) => ({
    key: p.key,
    name: p.name,
    nVertices: p.nVertices,
    nFaces: p.nFaces,
    nTopFaces: p.nTopFaces,
    positions: view(p.positions, Float32Array).subarray(0, p.nVertices * 3),
    indices: view(p.indices, Uint32Array).subarray(0, p.nFaces * 3),
    cellMean: p.cellMean ? view(p.cellMean, Float32Array).subarray(0, p.nVertices) : null,
  }));
  return { meta: header.meta, parts };
}
