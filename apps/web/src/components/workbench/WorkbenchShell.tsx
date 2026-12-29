import { lazy, Suspense } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  ArrowLeft,
  ArrowUpRight,
  BookOpen,
  Eye,
  Flame,
  FlaskConical,
  GitCompare,
  Network,
  LayoutGrid,
  Layers as LayersIcon,
  ScanSearch,
  ShieldAlert,
} from 'lucide-react';
import { useWorkbench } from '../../state/useWorkbench';
import type { VisualizationTab } from '../../state/WorkbenchContext';
import { useOnboardingTour } from '../../state/useOnboardingTour';
import { ThemeToggle } from '../ui/ThemeToggle';
import { HelpButton } from '../ui/HelpButton';
import { OnboardingTour } from './OnboardingTour';
import styles from './WorkbenchShell.module.css';

// Lazy-loaded per tab so a visitor who only opens, say, the Features tab
// never downloads onnxruntime-web's JS wrapper (~500KB) at all — that code
// only lives in the Grad-CAM, Layers, Compare, and Occlusion chunks, the
// only tabs that actually run model inference.
const GradCamView = lazy(() =>
  import('../visualizations/GradCamView').then((m) => ({ default: m.GradCamView })),
);
const LayersView = lazy(() =>
  import('../visualizations/LayersView').then((m) => ({ default: m.LayersView })),
);
const FeatureVizView = lazy(() =>
  import('../visualizations/FeatureVizView').then((m) => ({ default: m.FeatureVizView })),
);
const AdversarialView = lazy(() =>
  import('../visualizations/AdversarialView').then((m) => ({ default: m.AdversarialView })),
);
const CompareView = lazy(() =>
  import('../visualizations/CompareView').then((m) => ({ default: m.CompareView })),
);
const OcclusionView = lazy(() =>
  import('../visualizations/OcclusionView').then((m) => ({ default: m.OcclusionView })),
);

const ModelLabView = lazy(() =>
  import('../visualizations/ModelLabView').then((m) => ({ default: m.ModelLabView })),
);

const CounterfactualView = lazy(() =>
  import('../visualizations/CounterfactualView').then((m) => ({ default: m.CounterfactualView })),
);

const ResearchDashboard = lazy(() =>
  import('../visualizations/ResearchDashboard').then((m) => ({ default: m.ResearchDashboard })),
);

const IntelligenceView = lazy(() =>
  import('../visualizations/IntelligenceView').then((m) => ({ default: m.IntelligenceView })),
);

const TABS: {
  id: VisualizationTab;
  label: string;
  caption: string;
  status: 'live' | 'soon';
  icon: typeof Flame;
}[] = [
  {
    id: 'gradcam',
    label: 'Grad-CAM',
    caption: 'What drove the decision',
    status: 'live',
    icon: Flame,
  },
  {
    id: 'layers',
    label: 'Layers',
    caption: 'How depth builds meaning',
    status: 'live',
    icon: LayersIcon,
  },
  {
    id: 'features',
    label: 'Features',
    caption: 'What each filter detects',
    status: 'live',
    icon: LayoutGrid,
  },
  {
    id: 'adversarial',
    label: 'Adversarial',
    caption: 'How fragile is trust',
    status: 'live',
    icon: ShieldAlert,
  },
  {
    id: 'compare',
    label: 'Compare',
    caption: 'Live Grad-CAM vs precomputed Grad-CAM++',
    status: 'live',
    icon: GitCompare,
  },
  {
    id: 'occlusion',
    label: 'Occlusion',
    caption: 'What matters with no gradients at all',
    status: 'live',
    icon: ScanSearch,
  },
  {
    id: 'what-if',
    label: 'What if?',
    caption: 'Change the image and test the prediction',
    status: 'live',
    icon: FlaskConical,
  },
  {
    id: 'research',
    label: 'Research',
    caption: 'Evidence, metrics and reproducibility',
    status: 'live',
    icon: BookOpen,
  },
  {
    id: 'intelligence',
    label: 'Intelligence Lab',
    caption: 'Automated audits and advanced research',
    status: 'live',
    icon: FlaskConical,
  },
  {
    id: 'model-lab',
    label: 'Model Lab',
    caption: 'Compare classifiers and inspect input attribution',
    status: 'live',
    icon: Network,
  },
];

import { ExperimentBar } from './ExperimentBar';

const GROUPS: { label: string; ids: VisualizationTab[] }[] = [
  { label: 'Explore explanations', ids: ['gradcam', 'layers', 'features'] },
  { label: 'Test predictions', ids: ['what-if', 'occlusion', 'adversarial'] },
  { label: 'Compare & research', ids: ['compare', 'model-lab', 'research', 'intelligence'] },
];
const EXAMPLES: { label: string; filename: string; tab: VisualizationTab }[] = [
  { label: 'Explain a parachute', filename: 'sample_01_parachute.jpg', tab: 'gradcam' },
  { label: 'Hide parts of a dog', filename: 'sample_02_English_springer.jpg', tab: 'what-if' },
  { label: 'Compare models on a truck', filename: 'sample_04_garbage_truck.jpg', tab: 'model-lab' },
];

export function WorkbenchShell() {
  const { activeTab, setActiveTab, image, target, selectSample, setTarget } = useWorkbench();
  const reducedMotion = useReducedMotion();
  const { isOpen, openTour, dismissTour } = useOnboardingTour();
  const active = TABS.find((t) => t.id === activeTab)!;

  return (
    <div className={styles.shell}>
      <OnboardingTour open={isOpen} onDismiss={dismissTour} />

      <header className={styles.header}>
        <div className={styles.headerText}>
          <div className={styles.eyebrowRow}>
            <span className={styles.orb} aria-hidden="true">
              <Eye size={13} strokeWidth={2} />
            </span>
            <p className={styles.eyebrow}>Vision Interpretability Studio</p>
          </div>
          <h1 className={styles.title}>See inside the model</h1>
          <p className={styles.subtitle}>
            Inspect your images locally with three vision classifiers. Choose a visualization to get
            started.
          </p>
        </div>
        <div className={styles.headerActions}>
          <a href="/" className={styles.homeLink} aria-label="Back to homepage">
            <ArrowLeft size={16} aria-hidden="true" />
            <span>Home</span>
          </a>
          <HelpButton onClick={openTour} />
          <ThemeToggle />
        </div>
      </header>

      <div className={styles.workspace}>
        <aside className={styles.sidebar}>
          <nav className={`${styles.tabs} glass-panel-strong`} aria-label="Visualization mode">
            {GROUPS.map((group) => (
              <div className={styles.group} key={group.label}>
                <p className={styles.groupLabel}>{group.label}</p>
                <div className={styles.groupButtons}>
                  {group.ids.map((id) => {
                    const tab = TABS.find((item) => item.id === id)!;
                    const Icon = tab.icon;
                    const isActive = id === activeTab;
                    return (
                      <button
                        key={id}
                        type="button"
                        data-testid={`tab-${id}`}
                        className={`${styles.tabButton} ${isActive ? styles.tabButtonActive : ''}`}
                        aria-pressed={isActive}
                        onClick={() => setActiveTab(id)}
                      >
                        {isActive && (
                          <motion.span
                            layoutId={reducedMotion ? undefined : 'tab-indicator'}
                            className={styles.tabIndicator}
                            transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                          />
                        )}
                        <span className={styles.tabContent}>
                          <Icon size={16} strokeWidth={1.9} aria-hidden="true" />
                          <span>{tab.label}</span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </nav>
          <details className={`${styles.examples} glass-panel`}>
            <summary>Guided examples</summary>
            <div className={styles.exampleList}>
              {EXAMPLES.map((example) => (
                <button
                  type="button"
                  key={example.label}
                  onClick={() => {
                    selectSample(example.filename);
                    setTarget(null);
                    setActiveTab(example.tab);
                  }}
                >
                  <span>{example.label}</span>
                  <ArrowUpRight size={14} aria-hidden="true" />
                </button>
              ))}
            </div>
          </details>
        </aside>
        <div className={styles.content}>
          <ExperimentBar />
          <main className={`${styles.stage} glass-panel`}>
            <motion.div
              key={
                active.id +
                ':' +
                image.id +
                (active.id === 'gradcam' || active.id === 'what-if' ? ':' + target : '')
              }
              initial={reducedMotion ? false : { opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: reducedMotion ? 0 : 0.25, ease: [0.4, 0, 0.2, 1] }}
            >
              <p className={styles.stageCaption}>{active.caption}</p>

              <Suspense
                fallback={
                  <div role="status" className={styles.tabLoading}>
                    Loading {active.label}…
                  </div>
                }
              >
                {active.id === 'gradcam' && <GradCamView />}
                {active.id === 'layers' && <LayersView />}
                {active.id === 'features' && <FeatureVizView />}
                {active.id === 'adversarial' && <AdversarialView />}
                {active.id === 'compare' && <CompareView />}
                {active.id === 'occlusion' && <OcclusionView />}
                {active.id === 'model-lab' && <ModelLabView />}
                {active.id === 'what-if' && <CounterfactualView />}
                {active.id === 'research' && <ResearchDashboard />}
                {active.id === 'intelligence' && <IntelligenceView />}
              </Suspense>
            </motion.div>
          </main>
        </div>
      </div>
    </div>
  );
}
