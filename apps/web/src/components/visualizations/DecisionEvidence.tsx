import { useState } from 'react';
import { FlaskConical, ScanSearch } from 'lucide-react';
import { useWorkbench } from '../../state/useWorkbench';
import { useLatestRequest } from '../../state/useLatestRequest';
import { testAttributionRegions } from '../../lib/onnx/inference';
import type { InferenceResult } from '../../lib/onnx/inference';
import { compareEvidence, percent, planRegions } from '../../lib/explanation/evidence';
import type { RegionEvidence } from '../../lib/explanation/evidence';
import styles from './DecisionEvidence.module.css';

export function DecisionEvidence({
  crop,
  result,
  expert,
}: {
  crop: HTMLCanvasElement;
  result: InferenceResult;
  expert: boolean;
}) {
  const begin = useLatestRequest();
  const { image, recordExperiment, setActiveTab } = useWorkbench();
  const [status, setStatus] = useState<'idle' | 'running' | 'ready' | 'error'>('idle');
  const [evidence, setEvidence] = useState<RegionEvidence | null>(null);
  const [error, setError] = useState('');
  const plan = planRegions(result.gradcam);
  async function run() {
    const signal = begin();
    setStatus('running');
    setError('');
    setEvidence(null);
    try {
      const measured = await testAttributionRegions(crop, result, signal);
      if (signal.aborted) return;
      setEvidence(measured);
      if (!measured) {
        setStatus('ready');
        return;
      }
      const { original, high, low, plan } = measured;
      recordExperiment(image.id, {
        tool: 'Region evidence',
        model: 'ResNet-18',
        target: result.targetClassIndex,
        results: {
          plan,
          original: { score: original.score, prediction: original.prediction },
          high: { score: high.score, prediction: high.prediction },
          low: { score: low.score, prediction: low.prediction },
        },
      });
      setStatus('ready');
    } catch (err) {
      if (signal.aborted) return;
      setError(err instanceof Error ? err.message : 'Unable to measure regions');
      setStatus('error');
    }
  }
  const comparison = evidence ? compareEvidence(evidence) : null;
  return (
    <section className={`${styles.panel} glass-panel`} aria-labelledby="decision-evidence-heading">
      <div className={styles.head}>
        <div className={styles.icon}>
          <ScanSearch size={20} aria-hidden="true" />
        </div>
        <div>
          <h3 id="decision-evidence-heading">What actually matters?</h3>
          <p>Test whether the highlighted image regions affect the selected class score.</p>
        </div>
      </div>
      <button type="button" className={styles.secondary} onClick={() => setActiveTab('what-if')}>
        Try your own image changes →
      </button>
      {!plan ? (
        <p className={styles.note}>
          This heatmap has no meaningful spatial variation, so there is no reliable high-versus-low
          region ranking to test.
        </p>
      ) : (
        <>
          <p>
            The heatmap suggests where the model responds. Cover the most highlighted regions and
            compare them with an equally sized, less highlighted area. The result may support or
            contradict the heatmap.
          </p>
          <div className={styles.actions}>
            <button
              type="button"
              className={styles.primary}
              disabled={status === 'running'}
              onClick={() => void run()}
            >
              <FlaskConical size={16} aria-hidden="true" />
              {status === 'running'
                ? 'Testing regions…'
                : status === 'ready'
                  ? 'Run test again'
                  : 'Test highlighted regions'}
            </button>
            {status === 'running' && (
              <button
                type="button"
                className={styles.secondary}
                onClick={() => {
                  begin();
                  setStatus('idle');
                }}
              >
                Cancel
              </button>
            )}
          </div>
          {status === 'running' && (
            <p role="status">Running two independent predictions on masked copies…</p>
          )}
          {error && <p role="alert">{error}</p>}
        </>
      )}
      {evidence && comparison && (
        <div data-testid="region-evidence-result" className={styles.results}>
          <div className={styles.resultHeadline} aria-live="polite">
            <h4>
              {comparison.comparison === 'high'
                ? 'Score was lower with highlighted regions hidden'
                : comparison.comparison === 'low'
                  ? 'Score was lower with less highlighted regions hidden'
                  : 'Both masks produced similar scores'}
            </h4>
            <p>
              For <strong>{evidence.target}</strong>, the score {comparison.highEffect}
              {comparison.highEffect === 'changed little'
                ? ''
                : ` by ${(Math.abs(comparison.highDrop) * 100).toFixed(1) + ' percentage points'}`}{' '}
              after covering the most highlighted regions.
            </p>
          </div>
          <div className={styles.images}>
            {[
              { label: 'Original', data: evidence.original },
              { label: 'High activation hidden', data: evidence.high },
              { label: 'Low activation hidden', data: evidence.low },
            ].map(({ label, data }) => (
              <figure key={label} className={styles.imageCard}>
                <img src={data.imageUrl} alt={label + ' model crop'} />
                <figcaption>
                  <span>{label}</span>
                  <strong>{percent(data.score)}</strong>
                  <div className={styles.track} aria-hidden="true">
                    <div style={{ width: `${data.score * 100}%` }} />
                  </div>
                  <small>Top prediction: {data.prediction}</small>
                </figcaption>
              </figure>
            ))}
          </div>
          <p className={styles.note}>
            Both masks cover {(evidence.plan.coverage * 100).toFixed(0)}% of the same model crop.{' '}
            {comparison.highFlipped
              ? `Hiding high-activation regions changed the top prediction to ${evidence.high.prediction}.`
              : 'Hiding high-activation regions did not change the top prediction.'}{' '}
            {comparison.lowFlipped
              ? `The low-activation mask changed it to ${evidence.low.prediction}.`
              : ''}
          </p>
          <p className={styles.note}>
            Gray masking can introduce unfamiliar image patterns. This is measured sensitivity to
            these particular masks, not proof of what caused the decision.
          </p>
          {expert && (
            <div className={styles.details}>
              <h4>Experiment details</h4>
              <p>
                Target: {evidence.target} · {evidence.plan.width}×{evidence.plan.height} raw
                activation grid · gray fill RGB 127 · {evidence.plan.high.length} cells per mask.
              </p>
              <p>
                Signed score drop: high {(comparison.highDrop * 100).toFixed(2)} pp / low{' '}
                {(comparison.lowDrop * 100).toFixed(2)} pp. Difference{' '}
                {(comparison.gap * 100).toFixed(2)} pp.
              </p>
              <p>
                Grid indices (zero-based row-major): high {evidence.plan.high.join(', ')}; low{' '}
                {evidence.plan.low.join(', ')}.{' '}
                {evidence.plan.tiedBoundary ? 'Tied ranks were resolved deterministically. ' : ''}
                Differences within 0.5 pp are described as similar; this is a display tolerance, not
                a statistical test.
              </p>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
