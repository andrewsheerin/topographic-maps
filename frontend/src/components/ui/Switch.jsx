import styles from './Switch.module.css';

/** A labelled on/off switch (a real checkbox underneath, so it's keyboard-native). */
export default function Switch({ checked, onChange, label, hint, id, size = 'md' }) {
  return (
    <label className={size === 'sm' ? styles.rowSm : styles.row} htmlFor={id}>
      <span className={styles.text}>
        <span className={styles.label}>{label}</span>
        {hint && <span className={styles.hint}>{hint}</span>}
      </span>
      <span className={styles.track} data-on={checked}>
        <input
          id={id}
          className={styles.input}
          type="checkbox"
          checked={checked}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span className={styles.thumb} />
      </span>
    </label>
  );
}
