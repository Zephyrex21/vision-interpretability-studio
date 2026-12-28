import { useState } from 'react';
import { Link } from 'react-router-dom';
import { motion, useReducedMotion } from 'framer-motion';
import { ArrowRight, Code2, Eye, Lock } from 'lucide-react';
import styles from './Hero.module.css';

const GITHUB_URL = 'https://github.com/Zephyrex21/vision-interpretability-studio';
const SOURCE = '/samples/sample_02_English_springer.jpg';
const EXPLANATION = '/models/compare/gradcam_pp_02_English_springer.png';

export function Hero() {
  const [showExplanation, setShowExplanation] = useState(true);
  const reducedMotion = useReducedMotion();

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
            See beyond <span>the prediction.</span>
          </h1>
          <p className={styles.subtitle}>
            Explore what a trained vision model responds to, compare explanations and test its
            resilience. Six interactive tools, with no image uploads or backend.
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
              <dt>Interpretability tools</dt>
              <dd>6</dd>
            </div>
            <div>
              <dt>Reported val. accuracy</dt>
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
          <div className={styles.visualHeader}>
            <span className={styles.visualIcon}>
              <Eye size={18} aria-hidden="true" />
            </span>
            <div>
              <span className={styles.visualTitle}>Model inspection</span>
              <span className={styles.visualCaption}>ResNet-18 · Imagenette</span>
            </div>
            <span className={styles.previewTag}>Sample preview</span>
          </div>
          <div className={styles.imageStage}>
            <img src={SOURCE} alt="English springer sample image" className={styles.image} />
            <img
              src={EXPLANATION}
              alt="Precomputed Grad-CAM++ heatmap for the English springer sample"
              className={`${styles.image} ${styles.explanation}`}
              style={{ opacity: showExplanation ? 1 : 0 }}
              aria-hidden={!showExplanation}
            />
            <span className={styles.imageLabel}>
              {showExplanation ? 'Grad-CAM++ · precomputed' : 'Original sample'}
            </span>
          </div>
          <div className={styles.visualFooter}>
            <div className={styles.segmented} role="group" aria-label="Preview mode">
              <button
                type="button"
                aria-pressed={!showExplanation}
                onClick={() => setShowExplanation(false)}
              >
                Original
              </button>
              <button
                type="button"
                aria-pressed={showExplanation}
                onClick={() => setShowExplanation(true)}
              >
                Explanation
              </button>
            </div>
            <Link to="/app?tab=compare" className={styles.previewLink}>
              Compare live <ArrowRight size={14} />
            </Link>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
