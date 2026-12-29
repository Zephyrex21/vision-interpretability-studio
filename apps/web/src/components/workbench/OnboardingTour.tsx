import { useEffect, useRef } from 'react';
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion';
import styles from './OnboardingTour.module.css';

const HIGHLIGHTS = [
  {
    label: 'Grad-CAM',
    blurb: 'Upload any photo — inspect coarse class-specific activation regions, live.',
  },
  { label: 'Layers', blurb: 'Scrub through network depth: edges → textures → whole objects.' },
  { label: 'Features', blurb: 'Browse what individual filters have learned to detect.' },
  { label: 'Adversarial', blurb: 'A barely-visible pixel nudge that flips a confident answer.' },
  { label: 'Compare', blurb: 'Live Grad-CAM next to a precomputed Grad-CAM++ result.' },
  { label: 'Occlusion', blurb: 'Slide a blind spot across the image — no gradients needed.' },
  {
    label: 'What if?',
    blurb: 'Hide selected regions or change image quality, then test the prediction.',
  },
  {
    label: 'Research',
    blurb: 'Inspect frozen benchmark results, model errors and research evidence.',
  },
  {
    label: 'Intelligence Lab',
    blurb: 'Automated audits, learned feature space, uncertainty and runtime profiling.',
  },
  { label: 'Model Lab', blurb: 'Compare classifiers and inspect Integrated Gradients.' },
];

interface OnboardingTourProps {
  open: boolean;
  onDismiss: () => void;
}

/**
 * Presentational only — first-visit auto-show and the header's re-open
 * button both live in `useOnboardingTour`, so there's one source of truth
 * for whether this is open, not a local `useState` here that a re-open
 * button elsewhere would have no way to trigger.
 */
export function OnboardingTour({ open, onDismiss }: OnboardingTourProps) {
  const reducedMotion = useReducedMotion();
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const previousFocus = document.activeElement;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeButtonRef.current?.focus();

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onDismiss();
      if (e.key === 'Tab') {
        const controls = dialogRef.current?.querySelectorAll<HTMLElement>(
          'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex="0"]',
        );
        if (!controls?.length) return;
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (
          !dialogRef.current?.contains(document.activeElement) ||
          (e.shiftKey ? document.activeElement === first : document.activeElement === last)
        ) {
          e.preventDefault();
          (e.shiftKey ? last : first).focus();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = previousOverflow;
      if (previousFocus instanceof HTMLElement && previousFocus.isConnected) previousFocus.focus();
    };
  }, [open, onDismiss]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className={styles.backdrop}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onDismiss}
        >
          <motion.div
            ref={dialogRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby="onboarding-title"
            className={styles.card}
            initial={reducedMotion ? false : { opacity: 0, y: 16, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={reducedMotion ? { opacity: 0 } : { opacity: 0, y: 8, scale: 0.98 }}
            transition={
              reducedMotion ? { duration: 0 } : { type: 'spring', stiffness: 300, damping: 28 }
            }
            onClick={(e) => e.stopPropagation()}
          >
            <p className={styles.eyebrow}>Welcome</p>
            <h2 id="onboarding-title" className={styles.title}>
              See inside a real vision model
            </h2>
            <p className={styles.intro}>
              Live experiments run locally in your browser. The research dashboard shows measured
              offline benchmarks. No servers or uploads leaving your device.
            </p>

            <ul className={styles.list}>
              {HIGHLIGHTS.map((h) => (
                <li key={h.label} className={styles.listItem}>
                  <span className={styles.listLabel}>{h.label}</span>
                  <span className={styles.listBlurb}>{h.blurb}</span>
                </li>
              ))}
            </ul>

            <button
              ref={closeButtonRef}
              type="button"
              className={styles.dismissButton}
              onClick={onDismiss}
            >
              Start exploring
            </button>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
