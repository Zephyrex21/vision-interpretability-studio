import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, FlaskConical, RotateCcw, Upload } from 'lucide-react';
import { useWorkbench } from '../../state/useWorkbench';
import { useLatestRequest } from '../../state/useLatestRequest';
import {
  classifyModelCropWithGradCam,
  classifyPreparedCrop,
  CLASS_LABELS,
} from '../../lib/onnx/inference';
import type { ClassificationResult, InferenceResult } from '../../lib/onnx/inference';
import { drawModelInputCanvas, loadImageElement } from '../../lib/onnx/preprocess';
import { percent, planRegions } from '../../lib/explanation/evidence';
import {
  CHANGE_MODES,
  CROP_SIZE,
  GRID,
  LEVELS,
  modifyPixels,
  strengthLabel,
  uncertainty,
} from '../../lib/explanation/counterfactual';
import type { ChangeMode, Strength } from '../../lib/explanation/counterfactual';
import reliability from '../../data/reliabilitySummary.json';
import styles from './CounterfactualView.module.css';

type Baseline = { pixels: Uint8ClampedArray; url: string; inference: InferenceResult };
type Trial = { strength: Strength; prediction: ClassificationResult };
function canvasFromPixels(pixels: Uint8ClampedArray) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = CROP_SIZE;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');
  const data = ctx.createImageData(CROP_SIZE, CROP_SIZE);
  data.data.set(pixels);
  ctx.putImageData(data, 0, 0);
  return canvas;
}

export function CounterfactualView() {
  const { image, target, selectFile, recordExperiment } = useWorkbench();
  const beginLoad = useLatestRequest();
  const beginRun = useLatestRequest();
  const [baseline, setBaseline] = useState<Baseline | null>(null);
  const [mode, setMode] = useState<ChangeMode>('mask');
  const [strength, setStrength] = useState<Strength>(3);
  const [cells, setCells] = useState<number[]>([]);
  const [status, setStatus] = useState('Preparing original prediction…');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [trial, setTrial] = useState<Trial | null>(null);
  const [sweep, setSweep] = useState<Trial[]>([]);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const signal = beginLoad();
    async function load() {
      setLoading(true);
      setError('');
      setBaseline(null);
      setTrial(null);
      setSweep([]);
      setStatus('Preparing original prediction…');
      try {
        const source = await loadImageElement(image.url);
        signal.throwIfAborted();
        const crop = drawModelInputCanvas(source);
        const ctx = crop.getContext('2d');
        if (!ctx) throw new Error('Canvas unavailable');
        const inference = await classifyModelCropWithGradCam(crop, target ?? undefined);
        signal.throwIfAborted();
        const pixels = ctx.getImageData(0, 0, CROP_SIZE, CROP_SIZE).data;
        setBaseline({ pixels, url: crop.toDataURL(), inference });
        setCells(planRegions(inference.gradcam)?.high ?? []);
        setStatus('');
      } catch (err) {
        if (!signal.aborted) {
          setError(err instanceof Error ? err.message : 'Could not analyze image');
          setStatus('');
        }
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    }
    void load();
  }, [image.url, target, retry, beginLoad]);

  const preview = useMemo(
    () =>
      baseline
        ? canvasFromPixels(modifyPixels(baseline.pixels, mode, strength, cells)).toDataURL()
        : null,
    [baseline, mode, strength, cells],
  );
  const plan = baseline ? planRegions(baseline.inference.gradcam) : null;
  const original = baseline?.inference.classification;
  const monitored = baseline?.inference.targetClassIndex ?? 0;
  const targetLabel = CLASS_LABELS[monitored];
  const canRun = !!baseline && !busy && (mode !== 'mask' || cells.length > 0);
  function resetResults() {
    beginRun();
    setTrial(null);
    setSweep([]);
    setError('');
    setStatus('');
    setBusy(false);
  }
  function toggle(index: number) {
    resetResults();
    setCells((previous) =>
      previous.includes(index)
        ? previous.filter((i) => i !== index)
        : [...previous, index].sort((a, b) => a - b),
    );
  }
  async function run(allLevels: boolean) {
    if (!baseline || !canRun) return;
    const signal = beginRun();
    setBusy(true);
    setTrial(null);
    setSweep([]);
    setError('');
    const levels = allLevels ? LEVELS : [strength];
    const results: Trial[] = [];
    try {
      for (let i = 0; i < levels.length; i++) {
        signal.throwIfAborted();
        setStatus(`Testing change ${i + 1} of ${levels.length}…`);
        const level = levels[i];
        const crop = canvasFromPixels(modifyPixels(baseline.pixels, mode, level, cells));
        const prediction = await classifyPreparedCrop(crop, signal);
        results.push({ strength: level, prediction });
      }
      signal.throwIfAborted();
      setTrial(results.find((r) => r.strength === strength)!);
      if (allLevels) setSweep(results);
      recordExperiment(image.id, {
        tool: 'What if?',
        model: 'ResNet-18',
        target: monitored,
        results: {
          mode,
          grid: GRID,
          cells: mode === 'mask' ? cells : [],
          strengths: [...levels],
          original: baseline.inference.classification,
          originalUncertainty: uncertainty(baseline.inference.classification.probabilities),
          trials: results.map((r) => ({
            ...r,
            settings: strengthLabel(mode, r.strength),
            uncertainty: uncertainty(r.prediction.probabilities),
            targetChange:
              r.prediction.probabilities[monitored] -
              baseline.inference.classification.probabilities[monitored],
            flipped:
              r.prediction.predictedIndex !== baseline.inference.classification.predictedIndex,
          })),
        },
      });
      setStatus('');
    } catch (err) {
      if (!signal.aborted) {
        setError(err instanceof Error ? err.message : 'Experiment failed');
        setStatus('');
      }
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }
  const before = original ? uncertainty(original.probabilities) : null;
  const after = trial ? uncertainty(trial.prediction.probabilities) : null;
  const change =
    original && trial
      ? trial.prediction.probabilities[monitored] - original.probabilities[monitored]
      : 0;
  return (
    <section className={styles.lab} aria-label="Counterfactual lab">
      <header className={styles.header}>
        <div>
          <h2>What if the image changed?</h2>
          <p>Change part of the image or its quality and see how ResNet-18 actually responds.</p>
        </div>
        <label className={styles.upload}>
          <Upload size={16} aria-hidden="true" /> Choose local image
          <input
            type="file"
            accept="image/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) selectFile(f);
            }}
          />
        </label>
      </header>
      {loading && <p role="status">{status}</p>}
      {!baseline && error && (
        <div role="alert">
          {error}{' '}
          <button type="button" onClick={() => setRetry((n) => n + 1)}>
            Retry
          </button>
        </div>
      )}
      {baseline && original && (
        <>
          <div className={styles.modes} aria-label="Image change">
            {CHANGE_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-pressed={mode === m.id}
                disabled={busy}
                onClick={() => {
                  resetResults();
                  setMode(m.id);
                }}
              >
                <strong>{m.label}</strong>
                <small>{m.description}</small>
              </button>
            ))}
          </div>
          <div className={styles.editor}>
            <figure>
              <figcaption>
                <strong>Original model crop</strong>
                <span>
                  {mode === 'mask' ? 'Select or deselect squares to hide' : 'Unchanged source'}
                </span>
              </figcaption>
              <div className={styles.imageFrame}>
                <img src={baseline.url} alt="Original prepared model crop" />
                {mode === 'mask' && (
                  <div className={styles.regionGrid} role="group" aria-label="Select image regions">
                    {Array.from({ length: GRID * GRID }, (_, i) => (
                      <button
                        key={i}
                        type="button"
                        disabled={busy}
                        aria-label={`Region row ${Math.floor(i / GRID) + 1} column ${(i % GRID) + 1}`}
                        aria-pressed={cells.includes(i)}
                        onClick={() => toggle(i)}
                      />
                    ))}
                  </div>
                )}
              </div>
              {mode === 'mask' && (
                <div className={styles.presets}>
                  <button
                    type="button"
                    disabled={busy || !plan}
                    onClick={() => {
                      resetResults();
                      setCells(plan?.high ?? []);
                    }}
                  >
                    Highlighted
                  </button>
                  <button
                    type="button"
                    disabled={busy || !plan}
                    onClick={() => {
                      resetResults();
                      setCells(plan?.low ?? []);
                    }}
                  >
                    Less highlighted
                  </button>
                  <button
                    type="button"
                    disabled={busy || !cells.length}
                    onClick={() => {
                      resetResults();
                      setCells([]);
                    }}
                  >
                    <RotateCcw size={14} /> Clear
                  </button>
                  <span>
                    {cells.length}/25 regions · {cells.length * 4}% area
                  </span>
                </div>
              )}
            </figure>
            <figure>
              <figcaption>
                <strong>Changed image</strong>
                <span>Exact input sent to the model</span>
              </figcaption>
              {preview && (
                <img
                  className={styles.preview}
                  src={preview}
                  alt="Modified model crop"
                  data-testid="what-if-preview"
                />
              )}
              <div className={styles.levels} aria-label="Change strength">
                {LEVELS.map((level, i) => (
                  <button
                    type="button"
                    key={level}
                    disabled={busy}
                    aria-pressed={strength === level}
                    onClick={() => {
                      resetResults();
                      setStrength(level);
                    }}
                  >
                    {['Mild', 'Medium', 'Strong'][i]}
                  </button>
                ))}
              </div>
              <p>{strengthLabel(mode, strength)}</p>
            </figure>
          </div>
          <div className={styles.actions}>
            <button
              type="button"
              className={styles.primary}
              disabled={!canRun}
              onClick={() => void run(false)}
            >
              <FlaskConical size={16} /> Test change
            </button>
            <button type="button" disabled={!canRun} onClick={() => void run(true)}>
              Test all strengths
            </button>
            {busy && (
              <button type="button" onClick={resetResults}>
                Cancel
              </button>
            )}
            <span role="status">{status}</span>
          </div>
          {error && <p role="alert">{error}</p>}
          <div className={styles.comparison} aria-label="Prediction comparison">
            <article>
              <span>Before</span>
              <h3>{original.predictedLabel}</h3>
              <p>{percent(original.confidence)} top score</p>
              <div className={styles.track}>
                <span style={{ width: percent(original.confidence) }} />
              </div>
            </article>
            <ArrowRight className={styles.arrow} aria-hidden="true" />
            <article>
              <span>After</span>
              <h3>{trial?.prediction.predictedLabel ?? 'Not tested yet'}</h3>
              <p>
                {trial
                  ? percent(trial.prediction.confidence) + ' top score'
                  : 'Run a change to see the prediction.'}
              </p>
              {trial && (
                <div className={styles.track}>
                  <span style={{ width: percent(trial.prediction.confidence) }} />
                </div>
              )}
            </article>
          </div>
          {trial && before && after && (
            <section className={styles.result} data-testid="what-if-result" aria-live="polite">
              <h3>
                {trial.prediction.predictedIndex === original.predictedIndex
                  ? 'The top prediction stayed the same'
                  : 'The model changed its prediction'}
              </h3>
              <p>
                For <strong>{targetLabel}</strong>, the score went from{' '}
                <strong>{percent(original.probabilities[monitored])}</strong> to{' '}
                <strong>{percent(trial.prediction.probabilities[monitored])}</strong> (
                {change >= 0 ? '+' : ''}
                {(change * 100).toFixed(1)} percentage points).
              </p>
              <div className={styles.signals}>
                <div>
                  <span>Lead over runner-up</span>
                  <strong>
                    {percent(before.margin)} → {percent(after.margin)}
                  </strong>
                </div>
                <div>
                  <span>Score spread</span>
                  <strong>
                    {percent(before.entropy)} → {percent(after.entropy)}
                  </strong>
                </div>
              </div>
              <p>
                Higher score spread means probabilities are more evenly distributed. These are model
                uncertainty signals, not a guarantee of correctness.
              </p>
            </section>
          )}
          {sweep.length > 0 && (
            <section className={styles.sweep} data-testid="what-if-sweep">
              <h3>Response across strengths</h3>
              <p>
                Each change starts from the original crop. Bars track the same class: {targetLabel}.
              </p>
              {[{ strength: 0, prediction: original }, ...sweep].map((r) => (
                <div className={styles.sweepRow} key={r.strength}>
                  <span>
                    {r.strength === 0 ? 'Original' : strengthLabel(mode, r.strength as Strength)}
                  </span>
                  <div className={styles.track}>
                    <span style={{ width: percent(r.prediction.probabilities[monitored]) }} />
                  </div>
                  <strong>{percent(r.prediction.probabilities[monitored])}</strong>
                  <small>
                    {r.prediction.predictedLabel}
                    {r.prediction.predictedIndex !== original.predictedIndex ? ' · changed' : ''}
                  </small>
                </div>
              ))}
            </section>
          )}
          <p className={styles.note}>
            A change demonstrates sensitivity to these exact pixel changes, not why the network
            learned a concept. Hiding an object can change what the image depicts. The model
            recognizes only ten classes and cannot reliably detect unfamiliar images.
          </p>
        </>
      )}
      <details className={styles.reliability}>
        <summary>How reliable are these uncertainty signals?</summary>
        <p>
          On the frozen {reliability.clean.count}-image Imagenette validation sample,{' '}
          {reliability.clean.errors} predictions were incorrect. Entropy ranked errors above correct
          predictions with AUROC {reliability.clean.entropyAuroc.toFixed(3)} (0.5 random; 1.0
          perfect ordering).
        </p>
        <p>
          At a 90% top-score threshold, {reliability.clean.highScore.count}/
          {reliability.clean.count} inputs qualified; {reliability.clean.highScore.errors} of those
          were wrong. High scores can still be wrong.
        </p>
        <p>
          In the separate {reliability.shift.count}-image corruption pilot, these are measured rates
          across mild, medium and strong changes. Labels are assumed preserved and this is not an
          independent OOD test.
        </p>
        <div className={styles.pilot}>
          {reliability.shift.rows.map((row) => (
            <div key={row.mode}>
              <strong>{row.label}</strong>
              <span>{row.accuracies.map(percent).join(' → ')}</span>
            </div>
          ))}
        </div>
        <p>
          Strong blur: accuracy was {percent(reliability.shift.strongBlur.accuracy)} while mean top
          score was {percent(reliability.shift.strongBlur.mean_top_score)};{' '}
          {reliability.shift.strongBlur.highScore.errors} of{' '}
          {reliability.shift.strongBlur.highScore.count} predictions above the 90% threshold were
          wrong.
        </p>
        <a
          href="https://github.com/Zephyrex21/vision-interpretability-studio/tree/main/ml/reliability"
          target="_blank"
          rel="noreferrer"
        >
          View evaluation protocol and raw results
        </a>
      </details>
    </section>
  );
}
