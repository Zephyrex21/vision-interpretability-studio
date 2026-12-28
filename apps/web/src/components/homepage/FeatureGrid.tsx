import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  BookOpen,
  Flame,
  FlaskConical,
  GitCompare,
  Network,
  LayoutGrid,
  Layers as LayersIcon,
  ScanSearch,
  ShieldAlert,
} from 'lucide-react';
import styles from './FeatureGrid.module.css';

const FEATURES = [
  {
    tab: 'gradcam',
    icon: Flame,
    title: 'Grad-CAM',
    description: 'Inspect class-discriminative activation regions from a single forward pass.',
  },
  {
    tab: 'layers',
    icon: LayersIcon,
    title: 'Layers',
    description: 'Explore how spatial activation patterns change through the network.',
  },
  {
    tab: 'features',
    icon: LayoutGrid,
    title: 'Features',
    description:
      'Browse a gallery of what individual filters inside the network learned to detect, layer by layer.',
  },
  {
    tab: 'adversarial',
    icon: ShieldAlert,
    title: 'Adversarial',
    description: 'Test how small pixel perturbations can change model predictions.',
  },
  {
    tab: 'compare',
    icon: GitCompare,
    title: 'Compare',
    description: 'Compare Grad-CAM and Grad-CAM++ using sample galleries and a live playground.',
  },
  {
    tab: 'occlusion',
    icon: ScanSearch,
    title: 'Occlusion',
    description:
      "Slide a gray patch across the image and measure the confidence drop — no gradients, no weights, no access to the model's internals at all.",
  },
  {
    tab: 'what-if',
    icon: FlaskConical,
    title: 'What if?',
    description:
      'Hide image regions, change image quality, and test whether a real prediction changes.',
  },
  {
    tab: 'research',
    icon: BookOpen,
    title: 'Research',
    description:
      'Explore measured classification, calibration, attribution faithfulness, and robustness evidence.',
  },
  {
    tab: 'model-lab',
    icon: Network,
    title: 'Model Lab',
    description: 'Compare three classifiers on one image and inspect live Integrated Gradients.',
  },
] as const;

export function FeatureGrid() {
  return (
    <section id="features" className={styles.section}>
      <motion.div
        className={styles.intro}
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, margin: '-60px' }}
        variants={{ visible: { transition: { staggerChildren: 0.08 } } }}
      >
        <motion.p
          className={styles.eyebrow}
          variants={{ hidden: { opacity: 0, y: 12 }, visible: { opacity: 1, y: 0 } }}
        >
          Explore the studio
        </motion.p>
        <motion.h2
          className={styles.title}
          variants={{ hidden: { opacity: 0, y: 16 }, visible: { opacity: 1, y: 0 } }}
        >
          Choose an inspection tool
        </motion.h2>
        <motion.p
          className={styles.description}
          variants={{ hidden: { opacity: 0, y: 12 }, visible: { opacity: 1, y: 0 } }}
        >
          Explore trained vision models from different perspectives.
        </motion.p>
      </motion.div>

      <div className={styles.grid}>
        {FEATURES.map((feature, i) => (
          <motion.div
            key={feature.tab}
            className={styles.gridItem}
            initial={{ opacity: 0, y: 14 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-60px' }}
            transition={{ duration: 0.3, delay: i * 0.04 }}
          >
            <Link to={`/app?tab=${feature.tab}`} className={styles.card}>
              <span className={styles.iconChip} aria-hidden="true">
                <feature.icon size={20} strokeWidth={1.75} />
              </span>
              <h3 className={styles.cardTitle}>{feature.title}</h3>
              <p className={styles.cardDescription}>{feature.description}</p>
              <span className={styles.cardLink}>
                Try it
                <ArrowRight size={14} strokeWidth={2} />
              </span>
            </Link>
          </motion.div>
        ))}
      </div>
    </section>
  );
}
