import styles from './Field.module.css';

/**
 * Label + control (+ optional unit and hint). The control is passed as
 * children so the same wrapper serves inputs and selects. `inline` puts the
 * label beside a short control.
 */
export default function Field({ label, htmlFor, unit, hint, inline = false, children }) {
  return (
    <div className={inline ? styles.inline : styles.field}>
      <label className={styles.label} htmlFor={htmlFor}>
        {label}
      </label>
      <div className={styles.control}>
        {children}
        {unit && <span className={styles.unit}>{unit}</span>}
      </div>
      {hint && <p className={styles.hint}>{hint}</p>}
    </div>
  );
}
