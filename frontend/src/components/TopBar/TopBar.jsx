import Segmented from '../ui/Segmented.jsx';
import styles from './TopBar.module.css';

const STAGES = [
  { value: 'map', label: 'Map' },
  { value: 'model', label: 'Model' },
];

const THEMES = [
  { value: 'light', label: 'Light' },
  { value: 'dark', label: 'Dark' },
  { value: 'system', label: 'Auto' },
];

export default function TopBar({ stage, onStage, hasModel, theme, onTheme }) {
  return (
    <header className={styles.bar}>
      <div className={styles.brand}>
        <Mark />
        <span className={styles.wordmark}>
          Topo <span className={styles.wordmarkAccent}>Maps</span>
        </span>
        <span className={styles.tagline}>a place, printed</span>
      </div>
      <div className={styles.center}>
        <Segmented
          value={stage}
          options={STAGES.map((s) => (s.value === 'model' && !hasModel ? { ...s, label: 'Model' } : s))}
          onChange={onStage}
          ariaLabel="Stage"
        />
      </div>
      <div className={styles.right}>
        <Segmented value={theme} options={THEMES} onChange={onTheme} ariaLabel="Theme" size="sm" />
      </div>
    </header>
  );
}

function Mark() {
  return (
    <svg className={styles.mark} viewBox="0 0 32 32" aria-hidden="true">
      <path d="M2 26 L11 11 L16 18 L20 9 L30 26 Z" fill="currentColor" opacity="0.25" />
      <path d="M2 26 L11 11 L16 18 L20 9 L30 26" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" />
      <path d="M17.5 13.5 L20 9 L22.5 13.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" />
    </svg>
  );
}
