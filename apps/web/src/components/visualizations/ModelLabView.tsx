import { useState, useRef } from 'react';
import { SampleStrip } from '../ui/SampleStrip';
import { ProbabilityChart } from '../ui/ProbabilityChart';
import { useWorkbench } from '../../state/useWorkbench';
import { MODELS, MODEL_LABELS, supportsMethod, explainModel } from '../../lib/models/registry';
import type { ModelId, ExplanationMethod, ModelPrediction } from '../../lib/models/registry';
import { modelComparisonSummary, percent, points } from '../../lib/explanation/evidence';
import { useLatestRequest } from '../../state/useLatestRequest';
import styles from './ModelLabView.module.css';

type Result = {
  predictions: Record<ModelId, ModelPrediction>;
  target: number;
  completeness?: Awaited<ReturnType<typeof explainModel>>['completeness'];
};

export function ModelLabView() {
  const begin = useLatestRequest();
  const {
    image: sharedImage,
    target,
    setTarget,
    selectSample,
    selectFile,
    recordExperiment,
  } = useWorkbench();
  const [model, setModel] = useState<ModelId>('resnet18');
  const [method, setMethod] = useState<ExplanationMethod>('gradcam');
  const [steps, setSteps] = useState(16);
  const [status, setStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Result | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const inputCanvas = useRef<HTMLCanvasElement>(null);
  function reset() {
    begin();
    setBusy(false);
    setResult(null);
    setStatus('');
    setError('');
  }
  async function run() {
    const signal = begin();
    setBusy(true);
    setResult(null);
    setError('');
    setStatus('Loading models and image…');
    const url = sharedImage.url;
    try {
      const [{ loadImageElement }, { renderGradCamOverlay }, { drawModelInputCanvas }] =
        await Promise.all([
          import('../../lib/onnx/preprocess'),
          import('../../lib/gradcam/renderOverlay'),
          import('../../lib/image/preprocess'),
        ]);
      const image = await loadImageElement(url);
      signal.throwIfAborted();
      const [resnet, pooled] = await Promise.all([
        MODELS.resnet18.predict(image),
        MODELS['pooled-mlp'].predict(image),
      ]);
      signal.throwIfAborted();
      const predictions = { resnet18: resnet, 'pooled-mlp': pooled };
      const classIndex = target ?? resnet.predictedIndex;
      let completeness: Result['completeness'];
      if (supportsMethod(model, method)) {
        setStatus(method === 'ig' ? 'Loading gradient engine…' : 'Computing Grad-CAM…');
        const explanation = await explainModel(
          model,
          method,
          image,
          classIndex,
          steps,
          signal,
          (done, total) => {
            if (!signal.aborted) setStatus(`Integrated Gradients: ${done}/${total} passes`);
          },
        );
        signal.throwIfAborted();
        if (canvas.current)
          renderGradCamOverlay(canvas.current, image, explanation.map, { size: 320 });
        completeness = explanation.completeness;
      }
      if (inputCanvas.current) {
        inputCanvas.current.width = 160;
        inputCanvas.current.height = 160;
        inputCanvas.current.getContext('2d')?.drawImage(drawModelInputCanvas(image), 0, 0);
      }
      setResult({ predictions, target: classIndex, completeness });
      recordExperiment(sharedImage.id, {
        tool: 'Model Lab',
        model: model,
        target: classIndex,
        results: {
          predictions,
          method: supportsMethod(model, method) ? method : null,
          integrationIntervals: method === 'ig' && supportsMethod(model, method) ? steps : null,
          completeness,
        },
      });
      setStatus('');
    } catch (err) {
      if (!signal.aborted) {
        setError(err instanceof Error ? err.message : 'Analysis failed');
        setStatus('');
      }
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }
  const available = supportsMethod(model, method);
  const insight = result
    ? modelComparisonSummary(
        result.predictions.resnet18,
        result.predictions['pooled-mlp'],
        MODEL_LABELS,
        result.target,
      )
    : null;
  return (
    <section className={styles.lab}>
      <div>
        <h2>Model comparison &amp; attribution</h2>
        <p>
          Compare two real classifiers on the same Imagenette labels and image crop. Inspect a
          shared target with Grad-CAM or Integrated Gradients on ResNet-18.
        </p>
      </div>
      <SampleStrip
        activeFilename={sharedImage.sampleFilename}
        onSelect={(name) => {
          reset();
          selectSample(name);
        }}
      />
      <label className={styles.file}>
        Or choose a local image{' '}
        <input
          type="file"
          accept="image/*"
          onChange={(event) => {
            const selected = event.target.files?.[0];
            if (selected) {
              reset();
              selectFile(selected);
            }
          }}
        />
      </label>
      <div className={styles.controls}>
        <label>
          Explanation model
          <select
            value={model}
            onChange={(e) => {
              reset();
              setModel(e.target.value as ModelId);
            }}
          >
            {Object.values(MODELS).map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Method
          <select
            value={method}
            disabled={model === 'pooled-mlp'}
            onChange={(e) => {
              reset();
              setMethod(e.target.value as ExplanationMethod);
            }}
          >
            <option value="gradcam">Grad-CAM</option>
            <option value="ig">Integrated Gradients</option>
          </select>
        </label>
        <label>
          Target class
          <select
            value={target ?? 'auto'}
            onChange={(e) => {
              reset();
              setTarget(e.target.value === 'auto' ? null : Number(e.target.value));
            }}
          >
            <option value="auto">ResNet-18 prediction</option>
            {MODEL_LABELS.map((label, i) => (
              <option key={label} value={i}>
                {label}
              </option>
            ))}
          </select>
        </label>
        {method === 'ig' && model === 'resnet18' && (
          <label>
            Integration intervals
            <select
              value={steps}
              onChange={(e) => {
                reset();
                setSteps(Number(e.target.value));
              }}
            >
              {[8, 16, 32, 64].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {!available && (
        <p className={styles.notice}>
          The pooled MLP supports classification only. It has no compatible convolutional activation
          map or integrated-gradient adapter.
        </p>
      )}
      {method === 'ig' && available && (
        <p className={styles.notice}>
          Integrated Gradients uses a neutral gray baseline and target logit. The overlay shows
          absolute attribution magnitude; the signed sum is used for completeness. Initial gradient
          weights load on demand.
        </p>
      )}
      <div className={styles.actions}>
        <button className={styles.primary} disabled={busy} onClick={() => void run()}>
          {busy ? 'Analyzing…' : 'Run comparison'}
        </button>
        {busy && <button onClick={reset}>Cancel</button>}
        <span role="status">{status}</span>
      </div>
      {error && (
        <p role="alert" className={styles.error}>
          {error}
        </p>
      )}
      <div hidden={!result} className={styles.results}>
        <div className={styles.visuals}>
          <figure>
            <canvas ref={inputCanvas} />
            <figcaption>Shared model crop</figcaption>
          </figure>
          {available && (
            <figure>
              <canvas ref={canvas} />
              <figcaption>
                {method === 'ig' ? 'IG magnitude' : 'Grad-CAM'} ·{' '}
                {result ? MODEL_LABELS[result.target] : ''}
              </figcaption>
            </figure>
          )}
        </div>
        {result && (
          <>
            {insight && (
              <article className={styles.completeness}>
                <h3>
                  {insight.agreement
                    ? 'Both models chose the same class'
                    : 'The models came to different conclusions'}
                </h3>
                <p>
                  ResNet-18 chose <strong>{insight.firstLabel}</strong>; the pooled MLP chose{' '}
                  <strong>{insight.secondLabel}</strong>.
                </p>
                <p>
                  For the shared target <strong>{insight.targetLabel}</strong>, ResNet-18 scored{' '}
                  {percent(insight.firstScore)} and the pooled MLP scored{' '}
                  {percent(insight.secondScore)} — a difference of {points(insight.gap)}. Neither
                  agreement nor a higher score establishes which model is correct on this image.
                </p>
              </article>
            )}
            <div className={styles.cards}>
              {Object.values(MODELS).map((m) => {
                const p = result.predictions[m.id];
                return (
                  <article key={m.id}>
                    <h3>{m.name}</h3>
                    <p>{m.description}</p>
                    <strong>{MODEL_LABELS[p.predictedIndex]}</strong>
                    <p>Shared target score: {(p.probabilities[result.target] * 100).toFixed(1)}%</p>
                    <ProbabilityChart probabilities={p.probabilities} labels={MODEL_LABELS} />
                  </article>
                );
              })}
            </div>
            {result.completeness && (
              <article className={styles.completeness}>
                <h3>Integrated Gradients completeness</h3>
                <p>
                  Target logit change: {result.completeness.scoreDifference.toFixed(4)} · Signed
                  attribution sum: {result.completeness.attributionSum.toFixed(4)} · Absolute
                  residual: {result.completeness.residual.toFixed(4)}
                </p>
                <p>
                  {result.completeness.steps} intervals. A nonzero residual is numerical integration
                  error; try more intervals for a finer approximation.
                </p>
              </article>
            )}
          </>
        )}
      </div>
    </section>
  );
}
