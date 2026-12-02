import { useState } from 'react';

import styles from './Section.module.css';

/**
 * A panel section: numbered title, optional summary on the right, a body
 * that folds. Sections own their open state; `defaultOpen` seeds it.
 */
export default function Section({ step, title, summary, defaultOpen = true, children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className={styles.section} data-open={open}>
      <button
        type="button"
        className={styles.header}
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className={styles.step}>{step}</span>
        <span className={styles.title}>{title}</span>
        {summary && <span className={styles.summary}>{summary}</span>}
        <span className={styles.chevron} aria-hidden="true" />
      </button>
      {open && <div className={styles.body}>{children}</div>}
    </section>
  );
}
