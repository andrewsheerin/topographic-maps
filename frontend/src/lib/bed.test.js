// Bed fit with the prime tower a multicolor print needs beside the model.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { bedFit, primeTowerRoomMm } from './bed.js';

test('the tower needs its width, two brims and a clearance', () => {
  assert.equal(primeTowerRoomMm(), 35 + 2 * 3 + 5);
});

test('a model that fills the plate leaves no room for the tower', () => {
  const fit = bedFit([235, 231, 10], 256, 4);
  assert.equal(fit.modelFits, true);
  assert.equal(fit.towerFits, false);
  assert.equal(fit.fits, false);
  assert.equal(fit.maxShortSide, 256 - 46);
});

test('the tower fits beside a model that leaves a strip along either axis', () => {
  assert.equal(bedFit([235, 150, 10], 256, 4).fits, true);
  assert.equal(bedFit([150, 235, 10], 256, 4).fits, true);
  assert.equal(bedFit([235, 211, 10], 256, 4).towerFits, false);
  assert.equal(bedFit([235, 210, 10], 256, 4).towerFits, true);
});

test('a single-color print needs no tower, and an oversize model never fits', () => {
  assert.equal(bedFit([256, 256, 10], 256, 1).fits, true);
  assert.equal(bedFit([257, 100, 10], 256, 1).modelFits, false);
});
