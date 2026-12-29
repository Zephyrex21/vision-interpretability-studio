import { useState } from 'react';
import { useWorkbench } from '../../state/useWorkbench';
import { useLatestRequest } from '../../state/useLatestRequest';
import { percent } from '../../lib/explanation/evidence';
import scientific from '../../data/scientificValidation.json';
import evidence from '../../data/researchEvidence.json';
import { SAMPLE_IMAGES, sampleImageUrl } from '../../data/sampleImages';
import { loadArchive, saveArchive } from '../../lib/intelligence/archive';
import type { AuditEntry } from '../../lib/intelligence/archive';
import type { AuditResult, featureJourney, probeUnknown } from '../../lib/intelligence/engine';
import type { inspectCustom } from '../../lib/intelligence/customModel';
import type { profileRuntime } from '../../lib/intelligence/runtime';
import styles from './IntelligenceView.module.css';

const SECTIONS = [
  'Audit',
  'Validation',
  'Unfamiliar inputs',
  'Feature space',
  'Import model',
  'Runtime',
  'Archive',
] as const;
type Section = (typeof SECTIONS)[number];
const pp = (n: number) => (n * 100 >= 0 ? '+' : '') + (n * 100).toFixed(1) + ' pp';
function download(value: unknown, name: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }),
  );
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function Metrics({ items }: { items: [string, string][] }) {
  return (
    <div className={styles.metrics}>
      {items.map(([label, value]) => (
        <div key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </div>
      ))}
    </div>
  );
}
function AuditCard({ report }: { report: AuditResult }) {
  return (
    <div className={styles.panel} data-testid="intelligence-audit-result">
      <h3>
        {report.prediction} · {report.target} inspection
      </h3>
      <Metrics
        items={[
          ['Top model score', percent(report.confidence)],
          ['Normalized entropy', report.entropy.toFixed(3)],
          ['Selective policy', report.abstain ? 'Abstain' : 'Accepted'],
        ]}
      />
      <p>
        Decision score for fixed target <strong>{report.target}</strong>: {percent(report.baseline)}
        .{' '}
        {report.abstain
          ? 'The validation-selected confidence rule declined this prediction.'
          : 'Passing the confidence rule does not establish correctness or input familiarity.'}
      </p>
      <h3>Intervention evidence</h3>
      {report.region ? (
        <>
          <p>
            Same {percent(report.region.coverage)} of the crop masked for each region.{' '}
            {report.region.tiedBoundary ? 'Tied map boundaries make the ranking ambiguous.' : ''}
          </p>
          <Metrics
            items={[
              ['High activation mask', pp(report.region.high - report.baseline)],
              ['Low activation mask', pp(report.region.low - report.baseline)],
              ['50% brightness', pp(report.dark.score - report.baseline)],
            ]}
          />
          <p>
            {report.region.high < report.region.low
              ? 'High-activation masking reduced the chosen score more than low-activation masking.'
              : 'This trial did not support a stronger high-activation effect.'}{' '}
            This is sensitivity, not causal proof.
          </p>
        </>
      ) : (
        <p>
          Flat activation map: equal-area comparison is inconclusive. Brightness change:{' '}
          {pp(report.dark.score - report.baseline)}.
        </p>
      )}
      <h3>Model disagreement</h3>
      <div className={styles.tableWrap}>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Top class</th>
              <th>Target score</th>
            </tr>
          </thead>
          <tbody>
            {report.models.map((m) => (
              <tr key={m.name}>
                <td>{m.name}</td>
                <td>{m.prediction}</td>
                <td>{percent(m.score)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function IntelligenceView() {
  const { image, target, selectFile, recordExperiment } = useWorkbench();
  const begin = useLatestRequest();
  const [section, setSection] = useState<Section>('Audit');
  const [busy, setBusy] = useState(false),
    [status, setStatus] = useState(''),
    [error, setError] = useState('');
  const [audit, setAudit] = useState<AuditResult | null>(null);
  const [auditName, setAuditName] = useState('');
  const [batch, setBatch] = useState<{ name: string; report: AuditResult }[]>([]);
  const [unknown, setUnknown] = useState<Awaited<ReturnType<typeof probeUnknown>> | null>(null);
  const [features, setFeatures] = useState<Awaited<ReturnType<typeof featureJourney>> | null>(null);
  const [point, setPoint] = useState(0);
  const [custom, setCustom] = useState<Awaited<ReturnType<typeof inspectCustom>> | null>(null);
  const [runtime, setRuntime] = useState<Awaited<ReturnType<typeof profileRuntime>> | null>(null);
  const [gpu, setGpu] = useState(false);
  const [worker, setWorker] = useState(false);
  const [file, setFile] = useState<File | null>(null),
    [labels, setLabels] = useState(''),
    [size, setSize] = useState(160);
  const [archive, setArchive] = useState<AuditEntry[]>(() => {
    try {
      return loadArchive(localStorage);
    } catch {
      return [];
    }
  });
  const [compare, setCompare] = useState('');
  const [saved, setSaved] = useState('');
  async function run(
    job: (signal: AbortSignal, progress: (message: string) => void) => Promise<void>,
  ) {
    const signal = begin();
    setBusy(true);
    setError('');
    setSaved('');
    setStatus('Preparing…');
    try {
      await job(signal, (message) => {
        if (!signal.aborted) setStatus(message);
      });
    } catch (e) {
      if (!signal.aborted) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (!signal.aborted) {
        setBusy(false);
        setStatus('');
      }
    }
  }
  function switchSection(next: Section) {
    begin();
    setBusy(false);
    setStatus('');
    setError('');
    setSaved('');
    setSection(next);
  }
  function changeArchive(next: AuditEntry[]) {
    try {
      saveArchive(localStorage, next);
      setArchive(next);
      setSaved('Saved on this browser.');
    } catch {
      setError('Local storage unavailable or full. Export JSON instead.');
    }
  }
  function saveAudit(name: string, report: AuditResult) {
    changeArchive(
      [{ id: crypto.randomUUID(), at: new Date().toISOString(), name, report }, ...archive].slice(
        0,
        30,
      ),
    );
  }
  const selected = archive.find((x) => x.id === compare);
  const maxCoord = features
    ? Math.max(1, ...features.points.flatMap((p) => [Math.abs(p.x), Math.abs(p.y)]))
    : 1;
  const coord = (x: number) => 180 + (x / maxCoord) * 145;
  return (
    <section className={styles.lab} aria-label="Intelligence lab">
      <header>
        <h2>Intelligence Lab</h2>
        <p>
          Run measured model audits, inspect uncertainty and learned features, or evaluate
          compatible local models. All image processing stays in this browser.
        </p>
      </header>
      <nav className={styles.nav} aria-label="Intelligence section">
        {SECTIONS.map((s) => (
          <button key={s} aria-pressed={section === s} onClick={() => switchSection(s)}>
            {s}
          </button>
        ))}
      </nav>
      {(section === 'Audit' ||
        section === 'Feature space' ||
        section === 'Import model' ||
        section === 'Runtime') && (
        <label className={styles.upload}>
          Use your own image{' '}
          <input
            type="file"
            accept="image/*"
            disabled={busy}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) selectFile(f);
            }}
          />
        </label>
      )}
      {busy && (
        <div role="status" className={styles.status}>
          {status}
          <button
            onClick={() => {
              begin();
              setBusy(false);
              setStatus('Cancelled; an in-flight inference may finish silently.');
            }}
          >
            Cancel
          </button>
        </div>
      )}
      {!busy && status && <p role="status">{status}</p>}
      {error && (
        <p role="alert" className={styles.notice}>
          {error}
        </p>
      )}
      {saved && <p role="status">{saved}</p>}
      {section === 'Audit' && (
        <>
          <div className={styles.panel}>
            <h3>Automated decision audit</h3>
            <p>
              Fixed target, comparable masks, brightness sensitivity, selective confidence and
              three-model agreement. No LLM or invented explanation.
            </p>
            <div className={styles.actions}>
              <button
                className={styles.primary}
                disabled={busy}
                onClick={() => {
                  setAudit(null);
                  void run(async (signal, progress) => {
                    const { auditImage } = await import('../../lib/intelligence/engine');
                    const report = await auditImage(image.url, target, signal, progress);
                    signal.throwIfAborted();
                    setAuditName(image.name);
                    setAudit(report);
                    recordExperiment(image.id, {
                      tool: 'Intelligence audit',
                      model: 'three classifiers',
                      target: report.targetIndex,
                      results: report,
                    });
                  });
                }}
              >
                Analyze model decision
              </button>
              <button
                disabled={busy}
                onClick={() => {
                  setBatch([]);
                  void run(async (signal, progress) => {
                    const { auditImage } = await import('../../lib/intelligence/engine');
                    const results = [];
                    for (const sample of SAMPLE_IMAGES.slice(0, 3)) {
                      const report = await auditImage(
                        sampleImageUrl(sample.filename),
                        null,
                        signal,
                        (s) => progress(sample.label + ': ' + s),
                      );
                      results.push({ name: sample.label, report });
                    }
                    signal.throwIfAborted();
                    setBatch(results);
                  });
                }}
              >
                Audit 3 bundled samples
              </button>
            </div>
          </div>
          {audit && (
            <>
              <p>Audited image: {auditName}</p>
              <AuditCard report={audit} />
              <div className={styles.actions}>
                <button onClick={() => saveAudit(auditName, audit)}>Save audit locally</button>
                <button
                  onClick={() => download({ name: auditName, report: audit }, 'vision-audit.json')}
                >
                  Export audit JSON
                </button>
              </div>
            </>
          )}
          {!!batch.length && (
            <div className={styles.panel}>
              <h3>Batch results</h3>
              {batch.map((b) => (
                <p key={b.name}>
                  {b.name}: {b.report.prediction} ({percent(b.report.confidence)});{' '}
                  {b.report.abstain ? 'abstain' : 'accepted'}
                </p>
              ))}
              <button onClick={() => download(batch, 'vision-batch-audit.json')}>
                Export batch
              </button>
            </div>
          )}
        </>
      )}
      {section === 'Validation' && (
        <div className={styles.panel}>
          <h3>Scientific validation</h3>
          <p className={styles.notice}>
            Frozen checkpoint-selection validation; not an independent test. 2,000 class-stratified
            bootstrap resamples, seed 42.
          </p>
          <Metrics
            items={[
              ['Accuracy', percent(scientific.accuracy)],
              ['95% bootstrap interval', scientific.bootstrap95.map(percent).join(' – ')],
              ['Distinct examples', String(scientific.count)],
            ]}
          />
          <h3>Per-class recall · Wilson 95% intervals</h3>
          <div className={styles.tableWrap}>
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Correct / total</th>
                  <th>95% interval</th>
                </tr>
              </thead>
              <tbody>
                {scientific.perClass.map((c) => (
                  <tr key={c.label}>
                    <td>{c.label}</td>
                    <td>
                      {c.correct}/{c.total}
                    </td>
                    <td>{c.interval?.map(percent).join(' – ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            Interval estimates describe sampling variation under this validation protocol, not
            generalization to unknown datasets.
          </p>
          <h3>Paired attribution evidence</h3>
          <p>
            30 previously recorded validation images; paired mean AUC benefit over the same seeded
            random ordering, with 2,000 class-stratified bootstrap resamples and Holm-adjusted
            two-sided sign tests. Positive differences favor the explanation method.
          </p>
          <div className={styles.tableWrap} data-testid="research-attribution">
            <table>
              <thead>
                <tr>
                  <th>Method / metric</th>
                  <th>Benefit</th>
                  <th>95% interval</th>
                  <th>Wins / 30</th>
                  <th>Adjusted p</th>
                </tr>
              </thead>
              <tbody>
                {evidence.attribution.map((r) => (
                  <tr key={r.method + r.metric}>
                    <td>
                      {r.method === 'gradcam' ? 'Grad-CAM' : 'Grad-CAM++'} ·{' '}
                      {r.metric === 'insertion_auc' ? 'Insertion' : 'Deletion'}
                    </td>
                    <td>{r.meanDifference.toFixed(3)}</td>
                    <td>{r.interval.map((x) => x.toFixed(3)).join(' – ')}</td>
                    <td>
                      {r.wins}/{r.n}
                    </td>
                    <td>{r.holmP.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            Retrospective analysis; a single random ranking per image, not proof of causal validity.
          </p>
          <h3>Confidence calibration experiment</h3>
          <p>
            Temperature {evidence.calibration.temperature.toFixed(2)} selected on{' '}
            {evidence.calibration.calibrationCount} records; measured on the other{' '}
            {evidence.calibration.holdoutCount} validation records. Live predictions remain
            unchanged.
          </p>
          <Metrics
            items={[
              [
                'NLL before → after',
                evidence.calibration.before.nll.toFixed(3) +
                  ' → ' +
                  evidence.calibration.after.nll.toFixed(3),
              ],
              [
                'ECE before → after',
                percent(evidence.calibration.before.ece) +
                  ' → ' +
                  percent(evidence.calibration.after.ece),
              ],
              ['Held-subset accuracy', percent(evidence.calibration.after.accuracy)],
            ]}
          />
          <button onClick={() => download(evidence, 'vision-research-evidence.json')}>
            Export research evidence
          </button>
          <button onClick={() => download(scientific, 'vision-scientific-validation.json')}>
            Export validation evidence
          </button>
        </div>
      )}
      {section === 'Unfamiliar inputs' && (
        <div className={styles.panel}>
          <h3>External dataset · real far-OOD evaluation</h3>
          <p className={styles.notice}>
            300 balanced handwritten-digit examples from the independent UCI source, compared
            against 500 existing Imagenette validation examples. These are real optical digit
            samples, not natural-image near-OOD evidence.
          </p>
          <div data-testid="research-ood">
            <Metrics
              items={[
                ['Entropy AUROC', evidence.ood.metrics.entropy.auroc.toFixed(3)],
                [
                  '95% bootstrap interval',
                  evidence.ood.metrics.entropy.interval.map((x) => x.toFixed(3)).join(' – '),
                ],
                ['Low-confidence AUROC', evidence.ood.metrics.msp.auroc.toFixed(3)],
                [
                  'OOD incorrectly accepted by rule',
                  evidence.ood.ood.accepted +
                    '/' +
                    evidence.ood.ood.count +
                    ' (' +
                    percent(evidence.ood.ood.rate) +
                    ')',
                ],
                [
                  'Validation inputs accepted',
                  evidence.ood.id.accepted + '/' + evidence.ood.id.count,
                ],
              ]}
            />
          </div>
          <p>
            AUROC treats OOD as positive; higher is better. A high AUROC does not mean the fixed
            confidence threshold safely rejects every unknown input. No digit-classification
            accuracy is claimed.
          </p>
          <p>
            <a href="https://doi.org/10.24432/C50P49" target="_blank" rel="noreferrer">
              Dataset: Alpaydin &amp; Kaynak (1998), CC BY 4.0
            </a>
          </p>
          <button onClick={() => download(evidence, 'vision-research-evidence.json')}>
            Export research evidence
          </button>
          <h3>Selective prediction & unfamiliar inputs</h3>
          <p>
            Confidence is not OOD probability. A threshold targeting 98% empirical accepted accuracy
            (minimum 20 accepted) was selected on {scientific.calibrationCount} validation records
            and evaluated on a disjoint {scientific.holdoutCount}-record subset of the same
            validation split.
          </p>
          <Metrics
            items={[
              [
                'Selected threshold',
                scientific.policy ? percent(scientific.policy.threshold) : 'None',
              ],
              [
                'Held-subset coverage',
                scientific.policy ? percent(scientific.policy.coverage) : 'Not applicable',
              ],
              [
                'Accepted accuracy',
                scientific.policy?.accuracy != null
                  ? percent(scientific.policy.accuracy)
                  : 'Not applicable',
              ],
            ]}
          />
          <div className={styles.tableWrap}>
            <table>
              <thead>
                <tr>
                  <th>Threshold</th>
                  <th>Accepted</th>
                  <th>Coverage</th>
                  <th>Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {scientific.holdout.map((r) => (
                  <tr key={r.threshold}>
                    <td>{percent(r.threshold)}</td>
                    <td>
                      {r.accepted}/{r.total}
                    </td>
                    <td>{percent(r.coverage)}</td>
                    <td>{r.accuracy === null ? '—' : percent(r.accuracy)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button
            disabled={busy}
            className={styles.primary}
            onClick={() => {
              setUnknown(null);
              void run(async (signal, progress) => {
                const { probeUnknown } = await import('../../lib/intelligence/engine');
                const result = await probeUnknown(signal, progress);
                signal.throwIfAborted();
                setUnknown(result);
              });
            }}
          >
            Run synthetic unfamiliar-input probes
          </button>
          <p>
            Gray, checkerboard and seeded noise are diagnostic stress inputs, not a representative
            natural OOD benchmark.
          </p>
          {unknown && (
            <div data-testid="intelligence-probes">
              <table>
                <thead>
                  <tr>
                    <th>Input</th>
                    <th>Forced class</th>
                    <th>Score</th>
                    <th>Policy</th>
                  </tr>
                </thead>
                <tbody>
                  {unknown.map((r) => (
                    <tr key={r.pattern}>
                      <td>{r.pattern}</td>
                      <td>{r.prediction}</td>
                      <td>{percent(r.confidence)}</td>
                      <td>{r.abstain ? 'Abstain' : 'Accepted'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <button onClick={() => download(unknown, 'vision-unfamiliar-probes.json')}>
                Export probes
              </button>
            </div>
          )}
        </div>
      )}
      {section === 'Feature space' && (
        <div className={styles.panel}>
          <h3>Learned embedding space</h3>
          <p>
            Run actual ResNet-18 forwards on the current image and ten bundled reference images. PCA
            projects global-average pooled last-layer activations; nearest neighbors use
            full-dimensional Euclidean distance.
          </p>
          <button
            disabled={busy}
            className={styles.primary}
            onClick={() => {
              setFeatures(null);
              setPoint(0);
              void run(async (signal, progress) => {
                const { featureJourney } = await import('../../lib/intelligence/engine');
                const result = await featureJourney(image.url, image.name, signal, progress);
                signal.throwIfAborted();
                setFeatures(result);
              });
            }}
          >
            Extract & project embeddings
          </button>
          {features && (
            <div data-testid="intelligence-features">
              <Metrics
                items={[
                  ['Feature dimensions', String(features.dimensions)],
                  ['Reference images', String(features.points.length - 1)],
                  ['2D explained variance', percent(features.explained.reduce((a, b) => a + b, 0))],
                ]}
              />
              <svg
                className={styles.plot}
                viewBox="0 0 360 360"
                role="img"
                aria-label="PCA scatter of learned activations"
              >
                <path d="M15 180H345 M180 15V345" stroke="currentColor" opacity=".2" />
                {features.points.map((p, i) => (
                  <circle
                    key={i}
                    cx={coord(p.x)}
                    cy={coord(-p.y)}
                    r={point === i ? 8 : 5}
                    fill={i === 0 ? '#e09535' : '#8174ec'}
                    opacity={point === i ? 1 : 0.8}
                    onClick={() => setPoint(i)}
                  >
                    <title>
                      {p.name} · {p.prediction}
                    </title>
                  </circle>
                ))}
              </svg>
              <label>
                Inspect point{' '}
                <select value={point} onChange={(e) => setPoint(Number(e.target.value))}>
                  {features.points.map((p, i) => (
                    <option value={i} key={i}>
                      {i + 1}. {p.name}
                    </option>
                  ))}
                </select>
              </label>
              <p>
                Selected: {features.points[point].name} → {features.points[point].prediction}
              </p>
              <h3>Closest reference images</h3>
              {features.neighbors.map((n) => (
                <p key={n.index}>
                  {n.name} · distance {n.distance.toFixed(3)}
                </p>
              ))}
              <p>Small illustrative gallery; not population-level clustering evidence.</p>
              <button onClick={() => download(features, 'vision-feature-projection.json')}>
                Export projection
              </button>
            </div>
          )}
        </div>
      )}
      {section === 'Import model' && (
        <div className={styles.panel}>
          <h3>Compatible ONNX classifier</h3>
          <p>
            Only self-contained local float32 NCHW RGB classifiers, one input and one logits output,
            square size 32–512, up to 64 MiB. Normalization must be embedded in the model. Import
            only models you trust. No external data or attribution is supported.
          </p>
          <label>
            ONNX model{' '}
            <input
              type="file"
              accept=".onnx"
              disabled={busy}
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                setCustom(null);
              }}
            />
          </label>
          <label>
            Input size{' '}
            <input
              type="number"
              min={32}
              max={512}
              value={size}
              disabled={busy}
              onChange={(e) => {
                setSize(Number(e.target.value));
                setCustom(null);
              }}
            />
          </label>
          <label>
            Class labels in output order (one per line)
            <textarea
              rows={4}
              value={labels}
              disabled={busy}
              onChange={(e) => {
                setLabels(e.target.value);
                setCustom(null);
              }}
            />
          </label>
          <button
            disabled={busy || !file || !labels.trim()}
            className={styles.primary}
            onClick={() => {
              if (!file) return;
              setCustom(null);
              void run(async (signal, progress) => {
                progress('Loading compatible ONNX classifier');
                const [{ loadImageElement }, { inspectCustom }] = await Promise.all([
                  import('../../lib/onnx/preprocess'),
                  import('../../lib/intelligence/customModel'),
                ]);
                const result = await inspectCustom(
                  file,
                  await loadImageElement(image.url),
                  labels
                    .split('\n')
                    .map((x) => x.trim())
                    .filter(Boolean),
                  size,
                  signal,
                );
                signal.throwIfAborted();
                setCustom(result);
              });
            }}
          >
            Inspect & run model
          </button>
          {custom && (
            <div data-testid="intelligence-custom">
              <h3>{custom.prediction}</h3>
              <p>
                {custom.name} · {custom.bytes} bytes · {custom.latencyMs.toFixed(1)} ms
              </p>
              <p>
                SHA-256 <code>{custom.sha256}</code>
              </p>
              {custom.probabilities
                .map((score, i) => ({ score, label: custom.labels[i] }))
                .sort((a, b) => b.score - a.score)
                .slice(0, 5)
                .map((x) => (
                  <p key={x.label}>
                    {x.label}: {percent(x.score)}
                  </p>
                ))}
              <button onClick={() => download(custom, 'vision-imported-model.json')}>
                Export model inspection
              </button>
            </div>
          )}
        </div>
      )}
      {section === 'Runtime' && (
        <div className={styles.panel}>
          <h3>On-device runtime benchmark</h3>
          <p>
            One warmup and five timed forwards on the exact same crop. Experimental WebGPU provider
            is opt-in; WASM remains the default and never changes.
          </p>
          <label>
            <input
              type="checkbox"
              checked={gpu}
              disabled={busy}
              onChange={(e) => setGpu(e.target.checked)}
            />{' '}
            Try WebGPU if supported
          </label>
          <label>
            <input
              type="checkbox"
              checked={worker}
              disabled={busy}
              onChange={(e) => setWorker(e.target.checked)}
            />{' '}
            Test isolated WASM worker
          </label>
          <button
            disabled={busy}
            className={styles.primary}
            onClick={() => {
              setRuntime(null);
              void run(async (signal, progress) => {
                const [{ loadImageElement }, { profileRuntime }] = await Promise.all([
                  import('../../lib/onnx/preprocess'),
                  import('../../lib/intelligence/runtime'),
                ]);
                const result = await profileRuntime(
                  await loadImageElement(image.url),
                  gpu,
                  worker,
                  signal,
                  progress,
                );
                signal.throwIfAborted();
                setRuntime(result);
              });
            }}
          >
            Benchmark on this device
          </button>
          {runtime && (
            <div data-testid="intelligence-runtime">
              <Metrics
                items={[
                  ['WASM warm p50', runtime.wasm.p50.toFixed(1) + ' ms'],
                  ['WASM warm p95', runtime.wasm.p95.toFixed(1) + ' ms'],
                  ['Session wait', runtime.sessionWaitMs.toFixed(1) + ' ms'],
                ]}
              />
              <p>{runtime.gpuStatus}</p>
              {runtime.gpu && (
                <Metrics
                  items={[
                    ['WebGPU warm p50', runtime.gpu.timing.p50.toFixed(1) + ' ms'],
                    ['Maximum logit error', runtime.gpu.maxLogitError.toExponential(2)],
                    ['Top-1 parity', runtime.gpu.sameTop1 ? 'Agrees' : 'Differs'],
                  ]}
                />
              )}
              <p>{runtime.workerStatus}</p>
              {runtime.worker && (
                <Metrics
                  items={[
                    ['Worker WASM p50', runtime.worker.timing.p50.toFixed(1) + ' ms'],
                    ['Worker logit error', runtime.worker.maxLogitError.toExponential(2)],
                    ['Worker top-1 parity', runtime.worker.sameTop1 ? 'Agrees' : 'Differs'],
                  ]}
                />
              )}
              <p>{runtime.protocol}</p>
              <button onClick={() => download(runtime, 'vision-runtime.json')}>
                Export runtime measurements
              </button>
            </div>
          )}
        </div>
      )}
      {section === 'Archive' && (
        <div className={styles.panel}>
          <h3>Local audit archive</h3>
          <p>
            Explicitly saved audits persist on this browser (up to 30). They contain image names,
            scores and settings, never image pixels. Compare only matching targets and input
            identities; filenames do not prove identical pixels.
          </p>
          {archive.length ? (
            <>
              <button
                onClick={() =>
                  download({ schemaVersion: 1, entries: archive }, 'vision-audit-archive.json')
                }
              >
                Export archive
              </button>
              <label>
                Compare archived audit with current result{' '}
                <select value={compare} onChange={(e) => setCompare(e.target.value)}>
                  <option value="">Choose audit</option>
                  {archive.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name} · {a.at}
                    </option>
                  ))}
                </select>
              </label>
              {selected && (
                <>
                  <AuditCard report={selected.report} />
                  {audit && (
                    <p>
                      {selected.report.targetIndex === audit.targetIndex &&
                      selected.name === auditName
                        ? 'Current minus archived target score: ' +
                          pp(audit.baseline - selected.report.baseline) +
                          ' (same name/target, pixel identity unverified).'
                        : 'Current audit differs in target or image name; no numerical comparison.'}
                    </p>
                  )}
                </>
              )}
              {archive.map((a) => (
                <div key={a.id} className={styles.archiveRow}>
                  <div>
                    <strong>{a.name}</strong>
                    <p>
                      {a.report.prediction} · {percent(a.report.confidence)} · {a.at}
                    </p>
                  </div>
                  <button onClick={() => changeArchive(archive.filter((x) => x.id !== a.id))}>
                    Remove
                  </button>
                </div>
              ))}
            </>
          ) : (
            <p>No saved audits. Run an audit and choose Save audit locally.</p>
          )}
        </div>
      )}
    </section>
  );
}
