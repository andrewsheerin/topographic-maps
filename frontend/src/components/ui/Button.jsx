import styles from './Button.module.css';

/**
 * The one button. `variant`: default | primary | ghost | danger.
 * `size`: md | sm.
 */
export default function Button({
  variant = 'default',
  size = 'md',
  type = 'button',
  className = '',
  children,
  ...rest
}) {
  const classes = [styles.btn, styles[variant], size === 'sm' ? styles.sm : '', className]
    .filter(Boolean)
    .join(' ');
  return (
    <button type={type} className={classes} {...rest}>
      {children}
    </button>
  );
}
