import { useEffect, useState } from 'react';

import Button from '../ui/Button.jsx';
import * as api from '../../lib/api.js';
import { US_STATES } from '../../lib/usStates.js';
import styles from './PlacePicker.module.css';

/**
 * Search TIGER county subdivisions (cities/towns) by state and name, or take a
 * whole state's outline. Owns its search state; reports the chosen place
 * summary (onPick) or state abbreviation (onPickState) up.
 */
export default function PlacePicker({ onPick, onPickState, selectedGeoid }) {
  const [state, setState] = useState('');
  const [query, setQuery] = useState('');
  const [places, setPlaces] = useState([]);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const q = query.trim();
    if (!state && !q) {
      setPlaces([]);
      setError('');
      return undefined;
    }
    setSearching(true);
    const timer = setTimeout(async () => {
      try {
        setError('');
        setPlaces(await api.fetchPlaces({ state, q }));
      } catch (err) {
        setPlaces([]);
        setError(err.message);
      } finally {
        setSearching(false);
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [state, query]);

  const showEmpty = !searching && !error && (state || query.trim()) && places.length === 0;

  return (
    <div className={styles.picker}>
      <div className={styles.filters}>
        <select value={state} aria-label="State" onChange={(e) => setState(e.target.value)}>
          <option value="">All states</option>
          {US_STATES.map((s) => (
            <option key={s.value} value={s.value}>
              {s.label}
            </option>
          ))}
        </select>
        <input
          type="search"
          value={query}
          placeholder="Search towns and cities"
          aria-label="Search towns and cities"
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      {state && (
        <Button size="sm" onClick={() => onPickState(state)}>
          Use the whole state outline
        </Button>
      )}

      {!state && !query.trim() && (
        <p className={styles.note}>Pick a state or search by name (US Census boundaries).</p>
      )}
      {searching && <p className={styles.note}>Searching…</p>}
      {error && <p className={styles.error}>{error}</p>}
      {showEmpty && <p className={styles.note}>No matches. Try another spelling or state.</p>}

      {places.length > 0 && !searching && (
        <ul className={styles.results}>
          {places.map((p) => (
            <li key={p.geoid}>
              <button
                type="button"
                className={p.geoid === selectedGeoid ? `${styles.place} ${styles.placeActive}` : styles.place}
                onClick={() => onPick(p)}
              >
                <span className={styles.placeName}>
                  {p.name}
                  {p.county ? <span className={styles.placeMeta}> · {p.county} Co.</span> : null}
                </span>
                <span className={styles.placeMeta}>
                  {p.state} · ~{p.area_km2} km²
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
