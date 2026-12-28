import { useCallback, useEffect, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { CloudDownload, Flame, Loader2, Upload, Wand2 } from 'lucide-react';
import { classifyModelCropWithGradCam, CLASS_LABELS } from '../../lib/onnx/inference';
import type { ClassificationResult, InferenceResult } from '../../lib/onnx/inference';
import { loadImageElement, drawModelInputCanvas } from '../../lib/onnx/preprocess';
import { isSessionReady } from '../../lib/onnx/session';
import { renderGradCamOverlay } from '../../lib/gradcam/renderOverlay';
import { SAMPLE_IMAGES, sampleImageUrl } from '../../data/sampleImages';
import { HeatmapLegend } from '../ui/HeatmapLegend';
import { InfoTip } from '../ui/InfoTip';
import { ProbabilityChart } from '../ui/ProbabilityChart';
import { SectionHeader } from '../ui/SectionHeader';
import { SampleStrip } from '../ui/SampleStrip';
import { useLatestRequest } from '../../state/useLatestRequest';
import { DecisionEvidence } from './DecisionEvidence';
import { decisionSummary, percent } from '../../lib/explanation/evidence';
import styles from './GradCamView.module.css';

type Status = 'idle' | 'loading-model' | 'running' | 'ready' | 'error';

export function GradCamView() {
  const beginRequest = useLatestRequest();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [status, setStatus] = useState<Status>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [classification, setClassification] = useState<ClassificationResult | null>(null);
  const [activeSource, setActiveSource] = useState<string | null>(null);
  const [activeSampleFilename, setActiveSampleFilename] = useState<string | null>(null);
  const [evidenceInput, setEvidenceInput] = useState<{
    crop: HTMLCanvasElement;
    result: InferenceResult;
  } | null>(null);
  const [expert, setExpert] = useState(false);
  const [original, setOriginal] = useState(false);
  const [selectedClassOverride, setSelectedClassOverride] = useState<number | null>(null);

  const runInference = useCallback(
    async (imageUrl: string, targetClassIdx?: number) => {
      const signal = beginRequest();
      setClassification(null);
      setEvidenceInput(null);
      setOriginal(false);
      // isSessionReady() tells us whether the ~43MB model has already been
      // downloaded and initialized in this page load. First-ever inference
      // triggers that one-time download; every call after reuses the cached
      // session. These are very different wait times and deserve different
      // messages rather than one generic "loading" label.
      setStatus(isSessionReady() ? 'running' : 'loading-model');
      setErrorMessage(null);
      try {
        const img = await loadImageElement(imageUrl);
        if (signal.aborted) return;
        const crop = drawModelInputCanvas(img);
        const result = await classifyModelCropWithGradCam(crop, targetClassIdx);
        if (signal.aborted) return;
        setClassification(result.classification);

        const canvas = canvasRef.current;
        if (canvas) {
          renderGradCamOverlay(canvas, crop, result.gradcam, { exactCrop: true });
        }
        setEvidenceInput({ crop, result });
        setStatus('ready');
      } catch (err) {
        if (signal.aborted) return;
        console.error(err);
        setErrorMessage(err instanceof Error ? err.message : 'Inference failed');
        setStatus('error');
      }
    },
    [beginRequest],
  );

  useEffect(
    () => () => {
      if (activeSource?.startsWith('blob:')) URL.revokeObjectURL(activeSource);
    },
    [activeSource],
  );

  const handleSelectSample = useCallback(
    (filename: string) => {
      const url = sampleImageUrl(filename);
      setActiveSource(url);
      setActiveSampleFilename(filename);
      setSelectedClassOverride(null);
      void runInference(url);
    },
    [runInference],
  );

  const handleFileUpload = useCallback(
    (file: File) => {
      const url = URL.createObjectURL(file);
      setActiveSource(url);
      setActiveSampleFilename(null);
      setSelectedClassOverride(null);
      void runInference(url);
    },
    [runInference],
  );

  const handleClassOverride = useCallback(
    (classIdx: number) => {
      if (!activeSource) return;
      setSelectedClassOverride(classIdx);
      void runInference(activeSource, classIdx);
    },
    [activeSource, runInference],
  );

  // Load the first sample automatically so the tab never opens empty.
  useEffect(() => {
    if (activeSource === null) {
      handleSelectSample(SAMPLE_IMAGES[0].filename);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const summary = evidenceInput
    ? decisionSummary(
        evidenceInput.result.classification,
        CLASS_LABELS,
        evidenceInput.result.targetClassIndex,
      )
    : null;
  function toggleOriginal(show: boolean) {
    if (!evidenceInput || !canvasRef.current) return;
    setOriginal(show);
    if (show) {
      const ctx = canvasRef.current.getContext('2d');
      if (ctx)
        ctx.drawImage(evidenceInput.crop, 0, 0, canvasRef.current.width, canvasRef.current.height);
    } else
      renderGradCamOverlay(canvasRef.current, evidenceInput.crop, evidenceInput.result.gradcam, {
        exactCrop: true,
      });
  }

  return (
    <div className={styles.container}>
      <SectionHeader
        icon={Flame}
        eyebrow="Grad-CAM · decision guide"
        title="Understand the model’s decision"
        description={
          <>
            Pick a sample or upload a photo. See what the model predicts, where it responds, and
            test how covering those regions changes the prediction.
          </>
        }
      />

      <div className={styles.modeRow}>
        <span>Explanation detail</span>
        <div className={styles.segmented} role="group" aria-label="Explanation detail">
          <button type="button" aria-pressed={!expert} onClick={() => setExpert(false)}>
            Explore
          </button>
          <button type="button" aria-pressed={expert} onClick={() => setExpert(true)}>
            Research
          </button>
        </div>
      </div>
      <div className={styles.layout}>
        <div className={styles.canvasArea}>
          {evidenceInput && (
            <div className={styles.segmented} role="group" aria-label="Image display">
              <button type="button" aria-pressed={original} onClick={() => toggleOriginal(true)}>
                Original crop
              </button>
              <button type="button" aria-pressed={!original} onClick={() => toggleOriginal(false)}>
                Heatmap
              </button>
            </div>
          )}
          <div className={styles.canvasWrapper}>
            <canvas ref={canvasRef} className={styles.canvas} data-testid="gradcam-canvas" />
            <AnimatePresence>
              {(status === 'running' || status === 'loading-model') && (
                <motion.div
                  className={styles.loadingOverlay}
                  data-testid="model-loading-overlay"
                  data-loading-kind={status === 'loading-model' ? 'download' : 'inference'}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                >
                  {status === 'loading-model' ? (
                    <CloudDownload size={22} className={styles.loadingIcon} />
                  ) : (
                    <Loader2 size={22} className={styles.loadingSpinner} />
                  )}
                  <span>
                    {status === 'loading-model'
                      ? 'Downloading the neural network (43MB, one-time)…'
                      : 'Running the network on your image…'}
                  </span>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {classification && status !== 'error' && (
            <motion.div
              className={`${styles.resultCard} glass-panel-strong`}
              data-testid="gradcam-result"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              key={classification.predictedLabel + classification.confidence}
            >
              <div className={styles.resultHeader}>
                <span className={styles.resultLabel}>Prediction</span>
                <span className={styles.resultConfidenceChip}>
                  <InfoTip definition="The model’s softmax score for its top class. It is not a guarantee that the prediction is correct.">
                    {`${(classification.confidence * 100).toFixed(1)}% confident`}
                  </InfoTip>
                </span>
              </div>
              <p className={styles.resultValue}>{classification.predictedLabel}</p>
              {summary && (
                <div className={styles.decisionSummary}>
                  <p>
                    The next closest class is <strong>{summary.runner}</strong> (
                    {percent(summary.runnerScore)}). The top score is{' '}
                    {(summary.margin * 100).toFixed(1)} percentage points higher.
                  </p>
                  <p>
                    {summary.alternateTarget ? (
                      <>
                        You are inspecting <strong>{summary.targetLabel}</strong> (
                        {percent(summary.targetScore)}), not the model's top prediction.
                      </>
                    ) : (
                      <>
                        The highlighted regions show where the model responds more strongly to{' '}
                        <strong>{summary.targetLabel}</strong>.
                      </>
                    )}
                  </p>
                  <p>
                    Scores are model probabilities, not a guarantee of correctness. The heatmap
                    suggests regions; the region test checks their measured effect.
                  </p>
                </div>
              )}
              {expert && (
                <p className={styles.caption}>
                  Research: normalized CAM equals Grad-CAM for the shipped GAP/linear head. The raw
                  5×5 activation grid is upsampled for viewing; it is not pixel-exact causal
                  evidence.
                </p>
              )}
              <p className={styles.chartLabel}>Top 5 of 10 classes</p>
              <ProbabilityChart
                probabilities={classification.probabilities}
                labels={CLASS_LABELS}
              />
              <HeatmapLegend
                label="low activation → high activation"
                className={styles.legendSpacing}
              />
            </motion.div>
          )}

          {status === 'error' && (
            <div className={styles.errorCard}>
              Something went wrong running inference: {errorMessage}
            </div>
          )}
        </div>

        <div className={styles.sidebar}>
          <div className={`${styles.section} glass-panel`}>
            <h3 className={styles.sectionTitle}>Sample images</h3>
            <SampleStrip activeFilename={activeSampleFilename} onSelect={handleSelectSample} />
          </div>

          <div className={`${styles.section} glass-panel`}>
            <h3 className={styles.sectionTitle}>Or upload your own</h3>
            <label className={styles.uploadZone}>
              <input
                type="file"
                accept="image/*"
                className={styles.uploadInput}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFileUpload(file);
                }}
              />
              <Upload size={18} strokeWidth={1.8} />
              <span>Click to upload an image</span>
            </label>
          </div>

          {evidenceInput && (
            <DecisionEvidence
              key={activeSource + '-' + evidenceInput.result.targetClassIndex}
              crop={evidenceInput.crop}
              result={evidenceInput.result}
              expert={expert}
            />
          )}
          <div className={`${styles.section} glass-panel`}>
            <h3 className={styles.sectionTitle}>
              <Wand2 size={15} strokeWidth={1.8} aria-hidden="true" />
              See attention for a different class
            </h3>
            <p className={styles.sectionCaption}>
              The model recognizes ten classes. Choose a different class to inspect its activation
              regions without changing the actual prediction.
            </p>
            <div className={`${styles.classList} thin-scroll`}>
              <button
                type="button"
                className={styles.classButton}
                aria-pressed={selectedClassOverride === null}
                onClick={() => {
                  if (!activeSource) return;
                  setSelectedClassOverride(null);
                  void runInference(activeSource);
                }}
              >
                Predicted class (automatic)
              </button>
              {CLASS_LABELS.map((label, idx) => (
                <button
                  key={label}
                  type="button"
                  className={styles.classButton}
                  aria-pressed={selectedClassOverride === idx}
                  onClick={() => handleClassOverride(idx)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
