import { Download, History, Image as ImageIcon } from 'lucide-react';
import { useWorkbench } from '../../state/useWorkbench';
import { SAMPLE_IMAGES } from '../../data/sampleImages';
import labels from '../../data/classLabels.json';
import { experimentReport, reportMarkdown } from '../../state/experiment-report';
import styles from './ExperimentBar.module.css';

export function ExperimentBar() {
  const { image, target, selectSample, activeTab, history, clearHistory } = useWorkbench();
  function download(format: 'json' | 'md') {
    const report = experimentReport(history);
    const body = format === 'json' ? JSON.stringify(report, null, 2) : reportMarkdown(report);
    const url = URL.createObjectURL(
      new Blob([body], { type: format === 'json' ? 'application/json' : 'text/markdown' }),
    );
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'vision-studio-experiments.' + format;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return (
    <section className={styles.bar} aria-label="Shared experiment workspace">
      {activeTab === 'research' ? (
        <p>
          Frozen benchmark evidence · independent of the shared image. Your live experiment history
          is still available below.
        </p>
      ) : (
        <div className={styles.row}>
          <img className={styles.thumbnail} src={image.url} alt="" />
          <div className={styles.source}>
            <span>
              <ImageIcon size={14} aria-hidden="true" /> Shared image
            </span>
            <select
              aria-label="Shared image"
              value={image.sampleFilename ?? 'upload'}
              onChange={(e) => selectSample(e.target.value)}
            >
              {!image.sampleFilename && <option value="upload">{image.name}</option>}
              {SAMPLE_IMAGES.map((sample, i) => (
                <option key={sample.filename} value={sample.filename}>
                  {i + 1}. {sample.label}
                </option>
              ))}
            </select>
          </div>
          <div className={styles.target}>
            <span>Shared explanation target</span>
            <strong>{target === null ? 'Automatic · ResNet-18 prediction' : labels[target]}</strong>
            <small>
              {activeTab === 'features'
                ? 'Fixed filter gallery; shared input not used.'
                : activeTab === 'layers' || activeTab === 'occlusion' || activeTab === 'adversarial'
                  ? 'This tool uses features or its own clean prediction.'
                  : activeTab === 'compare'
                    ? 'Applies to live comparison only.'
                    : 'Change in Grad-CAM or Model Lab.'}
            </small>
          </div>
        </div>
      )}
      <details className={styles.history}>
        <summary>
          <History size={16} aria-hidden="true" /> Experiment history{' '}
          <strong>{history.length}</strong>
        </summary>
        <p>
          Last 50 completed runs in this session. Exports contain scores, settings and image names,
          not image bytes. Uploaded images must be supplied again to reproduce a run.
        </p>
        {history.length ? (
          <>
            <div className={styles.actions}>
              <button type="button" onClick={() => download('json')}>
                <Download size={15} /> Export JSON
              </button>
              <button type="button" onClick={() => download('md')}>
                Export Markdown
              </button>
              <button type="button" onClick={clearHistory}>
                Clear history
              </button>
            </div>
            <ol className={styles.entries}>
              {[...history].reverse().map((entry) => (
                <li key={entry.id}>
                  <strong>{entry.tool}</strong>
                  <span>
                    {entry.image.name} · {entry.model} ·{' '}
                    {entry.target === null ? 'No class override' : labels[entry.target]}
                  </span>
                  <small>{new Date(entry.timestamp).toLocaleTimeString()}</small>
                </li>
              ))}
            </ol>
          </>
        ) : (
          <p>No completed experiments yet.</p>
        )}
      </details>
    </section>
  );
}
