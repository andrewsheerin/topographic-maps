/* Does the print fit the plate? A multicolor print on a Bambu printer with
   an AMS shares the plate with the prime (wipe) tower, so the model needs a
   strip beside it along one axis. The tower's width is Bambu Studio's
   default "Prime tower width" (Process > Multimaterial), taken as square;
   its depth really depends on how much is purged per layer, and a terrain
   print changes filament on most layers, so square is a fair guess. The
   brim is the default "Prime tower brim width"; the clearance between the
   brim and the model is an assumption. Print-design values, not science. */

export const PRIME_TOWER_MM = 35;
export const PRIME_TOWER_BRIM_MM = 3;
export const OBJECT_CLEARANCE_MM = 5;

/** How much room the tower takes beside the model, mm. */
export function primeTowerRoomMm() {
  return PRIME_TOWER_MM + 2 * PRIME_TOWER_BRIM_MM + OBJECT_CLEARANCE_MM;
}

/** Fit of a model of `size` [x, y, z] mm on a square bed of `bedMm`, with
    the prime tower when the print uses more than one filament:
    { modelFits, towerFits, fits, room, maxShortSide }. The tower fits when
    the model plus the room it needs fits along either axis. */
export function bedFit(size, bedMm, nColors) {
  const [x, y] = size;
  const modelFits = x <= bedMm && y <= bedMm;
  const room = nColors > 1 ? primeTowerRoomMm() : 0;
  const towerFits =
    room === 0 || (x + room <= bedMm && y <= bedMm) || (y + room <= bedMm && x <= bedMm);
  return {
    modelFits,
    towerFits,
    fits: modelFits && towerFits,
    room,
    maxShortSide: bedMm - room,
  };
}
