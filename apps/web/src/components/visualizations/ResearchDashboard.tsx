import { useState } from 'react';
import { BookOpen, Download, ExternalLink, FileText } from 'lucide-react';
import research from '../../data/researchDashboard.json';
import { percent } from '../../lib/explanation/evidence';
import styles from './ResearchDashboard.module.css';

const MODELS = ['resnet18', 'compact-cnn', 'pooled-mlp'] as const;
type Model = (typeof MODELS)[number];
const SECTIONS = ['Overview', 'Classification', 'Explanations', 'Robustness', 'Evidence'] as const;
type Section = (typeof SECTIONS)[number];
const SHORT = [
  'Tench',
  'Springer',
  'Cassette',
  'Saw',
  'Church',
  'Horn',
  'Truck',
  'Pump',
  'Golf',
  'Chute',
];
const METHODS = ['gradcam', 'gradcam_plus_plus', 'random'] as const;
const METHOD_NAMES = {
  gradcam: 'Grad-CAM',
  gradcam_plus_plus: 'Grad-CAM++',
  random: 'Random ordering',
};
const REPO = 'https://github.com/Zephyrex21/vision-interpretability-studio/blob/main/';
const fmt = (n: number) => n.toFixed(3);
const size = (n: number) =>
  n >= 1e6 ? (n / 1e6).toFixed(2) + ' MB' : (n / 1e3).toFixed(1) + ' KB';
function Bar({ value, secondary = false }: { value: number; secondary?: boolean }) {
  return (
    <div className={styles.track} aria-hidden="true">
      <span className={secondary ? styles.secondaryBar : ''} style={{ width: percent(value) }} />
    </div>
  );
}
function Metric({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <article className={styles.metric}>
      <span>{label}</span>
      <strong>{value}</strong>
      {detail && <small>{detail}</small>}
    </article>
  );
}
function Overview({ go }: { go: (section: Section) => void }) {
  return (
    <>
      <div className={styles.metrics}>
        <Metric
          label="Validation images"
          value={String(research.dataset.count)}
          detail="50 per class · seed 42"
        />
        <Metric
          label="ResNet-18 top-1"
          value={percent(research.models.resnet18.classification.accuracy)}
          detail="480 / 500 correct"
        />
        <Metric label="Models compared" value="3" detail="Same crop and label space" />
        <Metric
          label="Explanation pilot"
          value={String(research.faithfulness.count)}
          detail="Paired insertion / deletion"
        />
      </div>
      <section className={styles.panel}>
        <div className={styles.panelHead}>
          <div>
            <h3>Accuracy, size and speed</h3>
            <p>
              Common 500-image validation manifest. Warm Node CPU/WASM inference, 30 crops per
              model.
            </p>
          </div>
          <button onClick={() => go('Classification')}>Inspect class metrics</button>
        </div>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Macro F1</th>
                <th>Artifact</th>
                <th>p50 / p95</th>
              </tr>
            </thead>
            <tbody>
              {MODELS.map((id) => {
                const m = research.models[id];
                return (
                  <tr key={id}>
                    <th scope="row">{m.name}</th>
                    <td>
                      <div className={styles.barValue}>
                        <Bar value={m.classification.accuracy} />
                        <strong>{percent(m.classification.accuracy)}</strong>
                      </div>
                    </td>
                    <td>{fmt(m.classification.macro_f1)}</td>
                    <td>{size(m.artifact.bytes)}</td>
                    <td>
                      {m.runtime.p50_ms.toFixed(2)} / {m.runtime.p95_ms.toFixed(2)} ms
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>
          ONNX classification size excludes the separate TF.js explanation weights. These timings
          exclude image decode and weight loading; they are not browser latency.
        </p>
      </section>
      <div className={styles.two}>
        <section className={styles.panel}>
          <h3>Do models agree?</h3>
          <p>Paired top-1 decisions across the same 500 inputs.</p>
          {Object.entries(research.pairwise).map(([key, row]) => (
            <div className={styles.agreement} key={key}>
              <span>
                {key
                  .split(' / ')
                  .map((id) => research.models[id as Model].name)
                  .join(' / ')}
              </span>
              <Bar value={row.agreement_count / row.count} />
              <strong>
                {row.agreement_count}/{row.count}
              </strong>
            </div>
          ))}
          <p className={styles.note}>Agreement does not establish correctness.</p>
        </section>
        <section className={styles.panel}>
          <h3>High scores can be wrong</h3>
          <p>Strong box blur, 20-image pilot.</p>
          {research.robustness.shift
            .filter((r) => r.mode === 'blur' && r.strength === 3)
            .map((r) => (
              <div key={r.label} className={styles.metrics}>
                <Metric label="Mean top score" value={percent(r.metrics.mean_top_score)} />
                <Metric
                  label="Accuracy"
                  value={percent(r.metrics.accuracy)}
                  detail={
                    r.metrics.highScore.errors +
                    '/' +
                    r.metrics.highScore.count +
                    ' high-score predictions wrong'
                  }
                />
              </div>
            ))}
          <button onClick={() => go('Robustness')}>Explore robustness</button>
        </section>
      </div>
    </>
  );
}

function Classification() {
  const [model, setModel] = useState<Model>('resnet18');
  const [rowPercent, setRowPercent] = useState(false);
  const [cell, setCell] = useState<[number, number]>([0, 0]);
  const [errorFilter, setErrorFilter] = useState('all');
  const data = research.models[model].classification;
  const [actual, predicted] = cell;
  const total = data.per_class[actual].support;
  const count = data.confusion_matrix[actual][predicted];
  return (
    <>
      <div className={styles.controls}>
        <label>
          Model{' '}
          <select
            aria-label="Model"
            value={model}
            onChange={(e) => {
              setModel(e.target.value as Model);
              setCell([0, 0]);
            }}
          >
            {MODELS.map((id) => (
              <option key={id} value={id}>
                {research.models[id].name}
              </option>
            ))}
          </select>
        </label>
        <p>500 validation images · ten classes · same label order</p>
      </div>
      <div className={styles.metrics}>
        <Metric label="Accuracy" value={percent(data.accuracy)} />
        <Metric label="Macro F1" value={fmt(data.macro_f1)} />
        <Metric
          label="Expected calibration error"
          value={percent(data.ece_10_bins)}
          detail="10 bins · lower is better"
        />
        <Metric
          label="Multiclass Brier score"
          value={fmt(data.brier_multiclass)}
          detail="Lower is better"
        />
      </div>
      <section className={styles.panel} data-testid="research-confusion">
        <div className={styles.panelHead}>
          <div>
            <h3>Confusion matrix</h3>
            <p>Rows = true label; columns = predicted label. Select a cell to inspect its count.</p>
          </div>
          <label className={styles.check}>
            <input
              type="checkbox"
              checked={rowPercent}
              onChange={(e) => setRowPercent(e.target.checked)}
            />{' '}
            Row percentages
          </label>
        </div>
        <div className={styles.scroll}>
          <table className={styles.matrix}>
            <caption className={styles.sr}>Confusion matrix, {research.models[model].name}</caption>
            <thead>
              <tr>
                <th scope="col">Actual ↓ / predicted →</th>
                {SHORT.map((label, i) => (
                  <th scope="col" key={label} title={research.labels[i]}>
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.confusion_matrix.map((row, i) => (
                <tr key={i}>
                  <th scope="row">{research.labels[i]}</th>
                  {row.map((n, j) => (
                    <td key={j}>
                      <button
                        type="button"
                        aria-label={`${research.labels[i]} predicted as ${research.labels[j]}: ${n} images`}
                        aria-pressed={i === actual && j === predicted}
                        className={i === j ? styles.diagonal : styles.offDiagonal}
                        style={
                          { '--intensity': n / data.per_class[i].support } as React.CSSProperties
                        }
                        onClick={() => setCell([i, j])}
                      >
                        {rowPercent ? Math.round((n / data.per_class[i].support) * 100) + '%' : n}
                      </button>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className={styles.cellDetail} aria-live="polite">
          <strong>
            {research.labels[actual]} → {research.labels[predicted]}
          </strong>{' '}
          · {count}/{total} images ({percent(count / total)}) ·{' '}
          {actual === predicted ? 'Correct classifications' : 'Misclassifications'}
        </p>
      </section>
      <div className={styles.two}>
        <section className={styles.panel}>
          <h3>Per-class performance</h3>
          <div className={styles.scroll}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>n</th>
                </tr>
              </thead>
              <tbody>
                {data.per_class.map((c, i) => (
                  <tr key={i}>
                    <th scope="row">{research.labels[i]}</th>
                    <td>{percent(c.precision)}</td>
                    <td>{percent(c.recall)}</td>
                    <td>{fmt(c.f1)}</td>
                    <td>{c.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        <section className={styles.panel}>
          <h3>Calibration by score range</h3>
          <p>
            Mean model confidence versus observed accuracy. Empty bins have no observations, not
            zero accuracy.
          </p>
          <div className={styles.legend}>
            <span>
              <i /> Mean confidence
            </span>
            <span>
              <i /> Observed accuracy
            </span>
          </div>
          <div className={styles.calibration} aria-hidden="true">
            {data.calibration_bins.map((b, i) => (
              <div key={i} className={styles.bin}>
                <div className={styles.binBars}>
                  <span style={{ height: percent(b.confidence ?? 0) }} />
                  <span style={{ height: percent(b.accuracy ?? 0) }} />
                </div>
                <small>{Math.round(b.lo * 100)}</small>
                <small>{b.count}</small>
              </div>
            ))}
          </div>
          <p className={styles.note}>
            Bottom row = bin sample count. Negative log likelihood:{' '}
            {fmt(data.negative_log_likelihood)}.
          </p>
          <details>
            <summary>Exact calibration values</summary>
            <div className={styles.scroll}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>Score range</th>
                    <th>n</th>
                    <th>Confidence</th>
                    <th>Accuracy</th>
                  </tr>
                </thead>
                <tbody>
                  {data.calibration_bins.map((b) => (
                    <tr key={b.lo}>
                      <th scope="row">
                        {percent(b.lo)}–{percent(b.hi)}
                      </th>
                      <td>{b.count}</td>
                      <td>{b.confidence === null ? '—' : percent(b.confidence)}</td>
                      <td>{b.accuracy === null ? '—' : percent(b.accuracy)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </section>
      </div>
      <section className={styles.panel}>
        <div className={styles.panelHead}>
          <div>
            <h3>ResNet-18 error cases</h3>
            <p>
              {research.errors.length} recorded errors, sorted by highest top score. Only ResNet-18
              has per-image error records in this compact dashboard.
            </p>
          </div>
          <label>
            True class{' '}
            <select value={errorFilter} onChange={(e) => setErrorFilter(e.target.value)}>
              <option value="all">All classes</option>
              {research.labels.map((l, i) => (
                <option key={l} value={String(i)}>
                  {l}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Validation file</th>
                <th>Actual</th>
                <th>Predicted</th>
                <th>Top score</th>
              </tr>
            </thead>
            <tbody>
              {research.errors
                .filter((r) => errorFilter === 'all' || r.true === Number(errorFilter))
                .map((r) => (
                  <tr key={r.path}>
                    <td className={styles.path}>{r.path}</td>
                    <td>{research.labels[r.true]}</td>
                    <td>{research.labels[r.predicted]}</td>
                    <td>{percent(r.confidence)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>
          Original dataset files are not shipped. Use the manifest and authorized dataset archive to
          reproduce these errors.
        </p>
      </section>
    </>
  );
}

function Explanations() {
  const [kind, setKind] = useState<'insertion' | 'deletion'>('insertion');
  const [visible, setVisible] = useState<(typeof METHODS)[number][]>([...METHODS]);
  const { faithfulness: f } = research;
  return (
    <>
      <section className={styles.panel}>
        <h3>Explanation faithfulness</h3>
        <p>
          {f.count} balanced validation images · {f.protocol}
        </p>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Method</th>
                <th>Insertion AUC ↑</th>
                <th>Deletion AUC ↓</th>
                <th>Flip map similarity ↑</th>
              </tr>
            </thead>
            <tbody>
              {METHODS.map((method) => {
                const row = f.methods[method];
                return (
                  <tr key={method}>
                    <th scope="row">{METHOD_NAMES[method]}</th>
                    <td>
                      <div className={styles.barValue}>
                        <Bar value={row.insertion_auc} />
                        {fmt(row.insertion_auc)}
                      </div>
                    </td>
                    <td>
                      <div className={styles.barValue}>
                        <Bar value={row.deletion_auc} secondary />
                        {fmt(row.deletion_auc)}
                      </div>
                    </td>
                    <td>
                      {'flip_map_similarity' in row ? fmt(row.flip_map_similarity) : 'Not measured'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>
          Higher insertion and lower deletion AUC are favorable under this particular masking
          protocol. Random ordering is the baseline; neither AUC nor map similarity establishes
          causal or semantic correctness.
        </p>
      </section>
      <section className={styles.panel}>
        <div className={styles.panelHead}>
          <div>
            <h3>{kind === 'insertion' ? 'Insertion response' : 'Deletion response'}</h3>
            <p>
              Mean score for the original predicted class, at each fraction of pixels{' '}
              {kind === 'insertion' ? 'revealed' : 'hidden'}.
            </p>
          </div>
          <div className={styles.segment}>
            <button aria-pressed={kind === 'insertion'} onClick={() => setKind('insertion')}>
              Insertion
            </button>
            <button aria-pressed={kind === 'deletion'} onClick={() => setKind('deletion')}>
              Deletion
            </button>
          </div>
        </div>
        <div className={styles.filters}>
          {METHODS.map((id, i) => (
            <label className={styles.check} key={id}>
              <input
                type="checkbox"
                checked={visible.includes(id)}
                onChange={(e) =>
                  setVisible((prev) =>
                    e.target.checked ? [...prev, id] : prev.filter((x) => x !== id),
                  )
                }
              />
              <i
                className={styles.dot}
                style={{
                  background: ['var(--accent-strong)', 'var(--success)', 'var(--warning)'][i],
                }}
              />
              {METHOD_NAMES[id]}
            </label>
          ))}
        </div>
        <div
          className={styles.chart}
          role="img"
          aria-label={`${kind} response chart; exact values in the table below`}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((y) => (
            <div key={y} className={styles.gridline} style={{ bottom: percent(y) }}>
              <span>{percent(y)}</span>
            </div>
          ))}
          {METHODS.filter((id) => visible.includes(id)).map((id) => {
            const values =
              f.methods[id][kind === 'insertion' ? 'insertion_curve' : 'deletion_curve'];
            const color = ['var(--accent-strong)', 'var(--success)', 'var(--warning)'][
              METHODS.indexOf(id)
            ];
            return values.map((y, i) => (
              <div
                key={id + i}
                className={styles.chartPoint}
                style={{ left: percent(f.fractions[i]), bottom: percent(y), background: color }}
                title={METHOD_NAMES[id] + ': ' + percent(y)}
              />
            ));
          })}
        </div>
        <div className={styles.chartLabels}>
          {f.fractions.map((v) => (
            <span key={v}>{percent(v)}</span>
          ))}
        </div>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Fraction</th>
                {METHODS.filter((id) => visible.includes(id)).map((id) => (
                  <th key={id}>{METHOD_NAMES[id]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {f.fractions.map((fraction, i) => (
                <tr key={fraction}>
                  <th scope="row">{percent(fraction)}</th>
                  {METHODS.filter((id) => visible.includes(id)).map((id) => (
                    <td key={id}>
                      {percent(
                        f.methods[id][kind === 'insertion' ? 'insertion_curve' : 'deletion_curve'][
                          i
                        ],
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className={styles.panel}>
        <h3>Equal-area masking demonstration</h3>
        <p>Three bundled demos, identical 20% masks. Illustrative—not an independent dataset.</p>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Target</th>
                <th>Original</th>
                <th>High activation hidden</th>
                <th>Low activation hidden</th>
              </tr>
            </thead>
            <tbody>
              {f.decisionPilot.map((r) => (
                <tr key={r.file}>
                  <th scope="row">{r.target}</th>
                  <td>{percent(r.original)}</td>
                  <td>{percent(r.high)}</td>
                  <td>{percent(r.low)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

function Robustness() {
  const [test, setTest] = useState<'natural' | 'shift' | 'fgsm'>('natural');
  const clean = research.robustness.uncertainty;
  return (
    <>
      <div className={styles.metrics}>
        <Metric
          label="Entropy error AUROC"
          value={fmt(clean.entropyAuroc)}
          detail="500 clean validation inputs"
        />
        <Metric label="Low-margin AUROC" value={fmt(clean.lowMarginAuroc)} />
        <Metric
          label="High-score errors"
          value={`${clean.highScore.errors}/${clean.highScore.count}`}
          detail="Top score ≥90%"
        />
        <Metric label="Clean errors" value={`${clean.errors}/${clean.count}`} />
      </div>
      <section className={styles.panel}>
        <h3>Stress-test protocols</h3>
        <div className={styles.segment}>
          <button aria-pressed={test === 'natural'} onClick={() => setTest('natural')}>
            Natural corruptions · 50
          </button>
          <button aria-pressed={test === 'shift'} onClick={() => setTest('shift')}>
            Live transforms · 20
          </button>
          <button aria-pressed={test === 'fgsm'} onClick={() => setTest('fgsm')}>
            FGSM · 10
          </button>
        </div>
        <p>
          {test === 'natural'
            ? 'Brightness, Gaussian noise and PIL Gaussian blur on a balanced validation subset.'
            : test === 'shift'
              ? 'Exact browser darkening, box blur and pixelation functions on a separate balanced validation subset.'
              : 'True-label gradient-sign perturbations on initially correct validation examples.'}{' '}
          These samples overlap the frozen validation manifest and use distinct protocols.
        </p>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Condition</th>
                <th>Accuracy</th>
                <th>Flips</th>
                <th>Initially correct → wrong</th>
              </tr>
            </thead>
            <tbody>
              {test === 'natural' &&
                research.robustness.natural.map((r) => (
                  <tr key={r.kind + r.severity}>
                    <th scope="row">
                      {r.kind} {r.severity || ''}
                    </th>
                    <td>
                      <div className={styles.barValue}>
                        <Bar value={r.accuracy} />
                        {r.correct}/{r.n}
                      </div>
                    </td>
                    <td>
                      {r.prediction_flips}/{r.n}
                    </td>
                    <td>
                      {r.initially_correct_now_wrong}/{r.initially_correct}
                    </td>
                  </tr>
                ))}
              {test === 'shift' &&
                research.robustness.shift.map((r) => (
                  <tr key={r.mode + r.strength}>
                    <th scope="row">
                      {r.mode} · {r.label}
                    </th>
                    <td>
                      <div className={styles.barValue}>
                        <Bar value={r.metrics.accuracy} />
                        {r.metrics.count - r.metrics.errors}/{r.metrics.count}
                      </div>
                    </td>
                    <td>
                      {r.metrics.flips}/{r.metrics.count}
                    </td>
                    <td>
                      {r.metrics.initially_correct_now_wrong}/{r.metrics.initially_correct}
                    </td>
                  </tr>
                ))}
              {test === 'fgsm' &&
                research.robustness.fgsm.map((r) => (
                  <tr key={r.epsilon}>
                    <th scope="row">ε = {r.epsilon}</th>
                    <td>
                      <div className={styles.barValue}>
                        <Bar value={r.accuracy} />
                        {r.correct}/{r.n}
                      </div>
                    </td>
                    <td>
                      {r.prediction_flips}/{r.n}
                    </td>
                    <td>
                      {r.initially_correct_now_wrong}/{r.initially_correct}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>
          Conditional failure denominators include only initially correct inputs. Corruption labels
          are assumed preserved; results are not standard ImageNet-C, independent test or certified
          OOD performance.
        </p>
      </section>
      <section className={styles.panel}>
        <h3>Confidence under image shift</h3>
        <p>
          All 20 pilot inputs were initially correct. Score and accuracy may diverge considerably
          under corruption.
        </p>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Condition</th>
                <th>Mean top score</th>
                <th>Accuracy</th>
                <th>Wrong among score ≥90%</th>
              </tr>
            </thead>
            <tbody>
              {research.robustness.shift.map((r) => (
                <tr key={r.mode + r.strength}>
                  <th scope="row">
                    {r.mode} · {r.label}
                  </th>
                  <td>{percent(r.metrics.mean_top_score)}</td>
                  <td>{percent(r.metrics.accuracy)}</td>
                  <td>
                    {r.metrics.highScore.errors}/{r.metrics.highScore.count}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>
          Uncertainty AUROC ranks errors, not out-of-distribution samples. There is no independent
          OOD benchmark.
        </p>
      </section>
    </>
  );
}

function Evidence() {
  return (
    <>
      <section className={styles.panel}>
        <h3>Evaluation provenance</h3>
        <dl className={styles.provenance}>
          <div>
            <dt>Dataset</dt>
            <dd>{research.dataset.name}</dd>
          </div>
          <div>
            <dt>Split</dt>
            <dd>{research.dataset.split}</dd>
          </div>
          <div>
            <dt>Sampling</dt>
            <dd>
              {research.dataset.sampling} · {research.dataset.seed}
            </dd>
          </div>
          <div>
            <dt>Preprocessing</dt>
            <dd>{research.preprocess}</dd>
          </div>
          <div>
            <dt>Host</dt>
            <dd>
              {research.environment.cpu} · {research.environment.node} · WASM threads:{' '}
              {research.environment.wasmThreads}
            </dd>
          </div>
        </dl>
      </section>
      <section className={styles.panel}>
        <h3>Model artifact identity</h3>
        {MODELS.map((id) => (
          <div key={id} className={styles.source}>
            <strong>
              {research.models[id].name} · {size(research.models[id].artifact.bytes)}
            </strong>
            <code>SHA-256: {research.models[id].artifact.sha256}</code>
          </div>
        ))}
      </section>
      <section className={styles.panel}>
        <h3>Reproduction sources</h3>
        <p>
          The dashboard is a generated snapshot of these reports, not a live inference run. Source
          hashes identify the exact evaluated evidence.
        </p>
        {research.sources.map((s) => (
          <div className={styles.source} key={s.key}>
            <a href={REPO + s.path} target="_blank" rel="noreferrer">
              {s.path}
              <ExternalLink size={14} />
            </a>
            <code>SHA-256: {s.sha256}</code>
          </div>
        ))}
      </section>
      <section className={styles.panel}>
        <h3>Numerical verification</h3>
        <div className={styles.metrics}>
          <Metric
            label="ONNX / TF.js logit error"
            value={research.parity.max_absolute_logit_error.toExponential(2)}
            detail={research.parity.count + ' exact prepared inputs'}
          />
          <Metric label="Top-1 agreement" value={percent(research.parity.top1_agreement)} />
          <Metric
            label="CNN JS / NumPy agreement"
            value={percent(research.cnnParity.top1_agreement)}
            detail={research.cnnParity.count + ' inputs'}
          />
          <Metric
            label="TF.js retained tensors"
            value={research.parity.tensors_before + ' → ' + research.parity.tensors_after}
          />
        </div>
        <p className={styles.note}>
          Parity does not establish browser/PIL preprocessing equality. {research.timingLimitations}
        </p>
      </section>
      <section className={styles.panel}>
        <h3>Limitations</h3>
        <ul className={styles.limitations}>
          {research.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
          <li>
            Notebook-reported validation accuracy (88.2%) and the later 500-image balanced sample
            (96.0%) have not been reconciled; neither implies independent test performance.
          </li>
        </ul>
      </section>
    </>
  );
}
function downloadResearch() {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(research, null, 2)], { type: 'application/json' }),
  );
  const a = document.createElement('a');
  a.href = url;
  a.download = 'vision-studio-research-dashboard.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export function ResearchDashboard() {
  const [section, setSection] = useState<Section>('Overview');
  return (
    <section className={styles.dashboard} aria-label="Research dashboard">
      <header className={styles.header}>
        <div>
          <div className={styles.kicker}>
            <BookOpen size={15} /> Research evidence
          </div>
          <h2>Research dashboard</h2>
          <p>Measured model behavior, reproducible experiments, and the limits of what we know.</p>
        </div>
        <button className={styles.export} onClick={downloadResearch}>
          <Download size={16} /> Export research JSON
        </button>
      </header>
      <aside className={styles.notice}>
        <FileText size={19} />
        <div>
          <strong>Validation evidence · not an independent test</strong>
          <p>
            The original notebook reported 88.2% validation accuracy; the later balanced 500-image
            benchmark measured {percent(research.models.resnet18.classification.accuracy)}. They are
            different protocols and the difference has not been reconciled.
          </p>
        </div>
      </aside>
      <nav className={styles.nav} aria-label="Research section">
        {SECTIONS.map((s) => (
          <button key={s} aria-pressed={section === s} onClick={() => setSection(s)}>
            {s}
          </button>
        ))}
      </nav>
      {section === 'Overview' && <Overview go={setSection} />}
      {section === 'Classification' && <Classification />}
      {section === 'Explanations' && <Explanations />}
      {section === 'Robustness' && <Robustness />}
      {section === 'Evidence' && <Evidence />}
    </section>
  );
}
