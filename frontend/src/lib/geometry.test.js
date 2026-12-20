// Rectangle detection (F-62) shares its rule with backend/core/rectangle.py.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { isLatLonRectangle, squareAroundPoint } from './geometry.js';

const feature = (ring) => ({ type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } });

test('rectangles from the draw tools and the GPS square are rectangles', () => {
  const leaflet = feature([[-70.7, 41.5], [-70.7, 42.1], [-69.9, 42.1], [-69.9, 41.5], [-70.7, 41.5]]);
  assert.ok(isLatLonRectangle(leaflet));
  assert.ok(isLatLonRectangle(squareAroundPoint(41.49, -71.31, 5)));
  assert.ok(isLatLonRectangle(feature([[0, 0], [1, 0], [1, 1], [0, 1]]))); // unclosed ring
});

test('other shapes are not', () => {
  assert.equal(isLatLonRectangle(feature([[0, 0], [1, 0.1], [0.9, 1], [-0.1, 0.9], [0, 0]])), false);
  assert.equal(isLatLonRectangle(feature([[0, 0], [1, 0], [1, 1], [0, 0]])), false);
  assert.equal(isLatLonRectangle({ type: 'Feature', geometry: { type: 'MultiPolygon', coordinates: [] } }), false);
  assert.equal(isLatLonRectangle(null), false);
});
