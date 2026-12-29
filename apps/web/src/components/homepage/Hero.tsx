import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { ArrowRight, Code2, Lock } from 'lucide-react';
import { NetworkDiagram } from './NetworkDiagram';
import styles from './Hero.module.css';

const GITHUB_URL = 'https://github.com/Zephyrex21/vision-interpretability-studio';
const HEADLINES = ['the prediction.', 'the pixels.', 'the model.', 'the confidence.'];

export function Hero() {
  const [headline, setHeadline] = useState(0);
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    if (reducedMotion) return;
    const interval = window.setInterval(() => {
      if (!document.hidden) setHeadline((index) => (index + 1) % HEADLINES.length);
    }, 3200);
    return () => window.clearInterval(interval);
  }, [reducedMotion]);

  return (
    <section id="top" className={styles.hero}>
      <div className={styles.layout}>
        <motion.div
          className={styles.text}
          initial={reducedMotion ? false : { opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          <span className={styles.eyebrow}>
            <Lock size={14} aria-hidden="true" />
            Private by design · runs in your browser
          </span>
          <h1 className={styles.title}>
            See beyond <span className={styles.srOnly}>the prediction.</span>
            <span
              className={styles.headlineSlot}
              aria-hidden="true"
              data-testid="rotating-headline"
            >
              <AnimatePresence initial={false} mode="wait">
                <motion.span
                  key={reducedMotion ? 0 : headline}
                  className={styles.gradientLine}
                  initial={reducedMotion ? false : { opacity: 0, y: 16, filter: 'blur(5px)' }}
                  animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
                  exit={{ opacity: 0, y: -12, filter: 'blur(4px)' }}
                  transition={{ duration: reducedMotion ? 0 : 0.3, ease: 'easeOut' }}
                >
                  {HEADLINES[reducedMotion ? 0 : headline]}
                </motion.span>
              </AnimatePresence>
            </span>
          </h1>
          <p className={styles.subtitle}>
            Explore what a trained vision model responds to, compare explanations and test its
            resilience. Eight interactive tools and a research dashboard, with no image uploads or
            backend.
          </p>
          <div className={styles.ctaRow}>
            <Link to="/app" className={styles.primaryCta}>
              Launch the Studio
              <ArrowRight size={18} />
            </Link>
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noopener noreferrer"
              className={styles.secondaryCta}
            >
              <Code2 size={18} />
              Source code
            </a>
          </div>
          <dl className={styles.stats}>
            <div>
              <dt>Studio sections</dt>
              <dd>10</dd>
            </div>
            <div>
              <dt>Notebook val. accuracy</dt>
              <dd>88.2%</dd>
            </div>
            <div>
              <dt>Local processing</dt>
              <dd>100%</dd>
            </div>
          </dl>
        </motion.div>

        <motion.div
          className={styles.visual}
          initial={reducedMotion ? false : { opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.1 }}
        >
          <NetworkDiagram />
        </motion.div>
      </div>
    </section>
  );
}
