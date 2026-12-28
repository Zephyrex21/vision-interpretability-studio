import benchmark from '../../data/robustnessBenchmark.json';
import styles from './RobustnessBenchmark.module.css';

const percent = (value: number) => `${(value * 100).toFixed(0)}%`;

export function RobustnessBenchmark() {
  return (
    <section className={`${styles.panel} glass-panel`} aria-labelledby="robustness-benchmark">
      <div className={styles.header}>
        <div>
          <h3 id="robustness-benchmark">Measured robustness</h3>
          <p>ResNet-18 · Offline validation pilots, not independent test results.</p>
        </div>
        <a
          href="https://github.com/Zephyrex21/vision-interpretability-studio/tree/main/ml/robustness"
          target="_blank"
          rel="noreferrer"
        >
          Protocol &amp; results ↗
        </a>
      </div>
      <div className={styles.grid}>
        <div>
          <h4>Image corruptions · {benchmark.corruptionCount} images</h4>
          {benchmark.corruptions.map((row) => (
            <div className={styles.row} key={row.label}>
              <span>{row.label}</span>
              <div className={styles.track} aria-hidden="true">
                <div style={{ width: percent(row.accuracy) }} />
              </div>
              <strong>{percent(row.accuracy)}</strong>
            </div>
          ))}
        </div>
        <div>
          <h4>FGSM · {benchmark.fgsmCount} images</h4>
          {benchmark.fgsm.map((row) => (
            <div className={styles.row} key={row.epsilon}>
              <span>ε = {row.epsilon.toFixed(2)}</span>
              <div className={styles.track} aria-hidden="true">
                <div style={{ width: percent(row.accuracy) }} />
              </div>
              <strong>{percent(row.accuracy)}</strong>
            </div>
          ))}
          <p className={styles.note}>
            Bars show accuracy against actual class labels. Small samples are exploratory; the two
            pilots have different denominators.
          </p>
        </div>
      </div>
      <div className={styles.footer}>
        <span>
          <strong>{benchmark.runtime.p50.toFixed(0)} ms</strong> warm median
        </span>
        <span>
          <strong>{benchmark.runtime.p95.toFixed(0)} ms</strong> warm p95
        </span>
        <span>Local Node WASM, not your browser speed</span>
      </div>
    </section>
  );
}
