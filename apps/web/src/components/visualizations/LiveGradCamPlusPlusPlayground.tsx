import { useCallback, useEffect, useRef, useState } from 'react';
import { CloudDownload, Loader2, Sparkles, Upload } from 'lucide-react';
import { InfoTip } from '../ui/InfoTip';
import { useWorkbench } from '../../state/useWorkbench';
import { useLatestRequest } from '../../state/useLatestRequest';
import styles from './LiveGradCamPlusPlusPlayground.module.css';

type Status = 'idle' | 'loading-engine' | 'running' | 'ready' | 'error';

const STATUS_COPY: Record<Status, string> = {
  idle: 'Click to upload a photo',
  'loading-engine': 'Downloading the attack engine (43MB, one-time)…',
  running: 'Computing both heatmaps…',
  ready: 'Click to try a different photo',
  error: 'Something went wrong — click to try again',
};

export function LiveGradCamPlusPlusPlayground() {
  const beginRequest = useLatestRequest();
  const { image, selectFile, recordExperiment, target } = useWorkbench();
  const [status, setStatus] = useState<Status>('idle');
  const [label, setLabel] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const gradcamCanvasRef = useRef<HTMLCanvasElement>(null);
  const gradcamPpCanvasRef = useRef<HTMLCanvasElement>(null);

  const runShared = useCallback(
    async (url: string) => {
      const signal = beginRequest();
      setErrorMessage(null);
      setStatus('loading-engine');
      try {
        // Both engines are dynamically imported — merely opening the
        // Compare tab (to see the 10 precomputed rows above) must not
        // trigger downloading onnxruntime-web's WASM runtime a second time
        // unnecessarily, nor @tensorflow/tfjs and its ~43MB weights, unless
        // this playground is actually used.
        const [onnxInference, onnxPreprocess, renderOverlay, tfjsLiveInference, tfjsModel] =
          await Promise.all([
            import('../../lib/onnx/inference'),
            import('../../lib/onnx/preprocess'),
            import('../../lib/gradcam/renderOverlay'),
            import('../../lib/tfjs/liveInference'),
            import('../../lib/tfjs/model'),
          ]);

        if (signal.aborted) return;
        setStatus(tfjsModel.isTfjsReady() ? 'running' : 'loading-engine');

        const img = await onnxPreprocess.loadImageElement(url);

        // Live Grad-CAM (exact, forward-only, ONNX) — fast, and likely
        // already cached if the visitor has used the Grad-CAM tab.
        if (signal.aborted) return;
        const gradcamResult = await onnxInference.classifyWithGradCam(img, target ?? undefined);
        if (signal.aborted) return;
        const gradcamCanvas = gradcamCanvasRef.current;
        if (gradcamCanvas) {
          renderOverlay.renderGradCamOverlay(gradcamCanvas, img, gradcamResult.gradcam, {
            size: 280,
          });
        }

        // Live Grad-CAM++ (true gradients, TF.js) — the actual new capability.
        const ppResult = await tfjsLiveInference.runLiveGradCamPlusPlus(
          img,
          gradcamResult.targetClassIndex,
        );
        if (signal.aborted) return;
        const ppCanvas = gradcamPpCanvasRef.current;
        if (ppCanvas) {
          renderOverlay.renderGradCamOverlay(ppCanvas, img, ppResult.gradcam, { size: 280 });
        }

        setLabel(gradcamResult.classification.predictedLabel);
        recordExperiment(image.id, {
          tool: 'Live comparison',
          model: 'ResNet-18 (ONNX / TF.js)',
          target: gradcamResult.targetClassIndex,
          results: {
            prediction: gradcamResult.classification.predictedLabel,
            probabilities: gradcamResult.classification.probabilities,
            gradcam: Array.from(gradcamResult.gradcam.cam),
            gradcamPlusPlus: Array.from(ppResult.gradcam.cam),
            width: gradcamResult.gradcam.width,
            height: gradcamResult.gradcam.height,
          },
        });
        setStatus('ready');
      } catch (err) {
        if (signal.aborted) return;
        console.error(err);
        setErrorMessage(err instanceof Error ? err.message : 'Something went wrong');
        setStatus('error');
      }
    },
    [beginRequest, image.id, recordExperiment, target],
  );

  // A local upload starts the live tool; simply switching tabs never loads TF.js for a sample.
  useEffect(() => {
    if (image.origin === 'compare') void runShared(image.url);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image.id]);

  const isBusy = status === 'loading-engine' || status === 'running';

  return (
    <div className={`${styles.container} glass-panel`}>
      <div className={styles.heading}>
        <Sparkles size={16} strokeWidth={1.8} className={styles.headingIcon} aria-hidden="true" />
        <h3 className={styles.title}>Try it on your own photo</h3>
      </div>
      <p className={styles.description}>
        The rows above compare live Grad-CAM against a Grad-CAM++ that was precomputed on Kaggle for
        10 fixed images. This computes{' '}
        <InfoTip definition="A real gradient computed live in your browser via a second engine (TensorFlow.js), not a lookup from a precomputed file — the same technique used for the Adversarial tab's live attack.">
          true Grad-CAM++
        </InfoTip>{' '}
        for any photo you upload, live. Loads the same ~43MB attack engine as the Adversarial tab's
        live playground (cached after first use).
      </p>

      <button
        type="button"
        disabled={isBusy}
        onClick={() => void runShared(image.url)}
        className={styles.sharedButton}
      >
        Run on shared image
      </button>
      <label className={`${styles.uploadZone} ${isBusy ? styles.uploadZoneBusy : ''}`}>
        <input
          type="file"
          accept="image/*"
          className={styles.uploadInput}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) selectFile(file);
          }}
        />
        {status === 'loading-engine' && (
          <CloudDownload size={18} className={styles.uploadIconAnimated} />
        )}
        {status === 'running' && <Loader2 size={18} className={styles.uploadIconSpin} />}
        {!isBusy && <Upload size={18} strokeWidth={1.8} />}
        <span>{STATUS_COPY[status]}</span>
      </label>

      {errorMessage && <p className={styles.errorText}>{errorMessage}</p>}

      <div className={styles.canvasRow}>
        <div className={styles.panel}>
          <canvas ref={gradcamCanvasRef} className={styles.canvas} />
          <span className={styles.panelLabel}>Grad-CAM · live</span>
        </div>
        <div className={styles.panel}>
          <canvas ref={gradcamPpCanvasRef} className={styles.canvas} />
          <span className={styles.panelLabel}>Grad-CAM++ · live</span>
        </div>
      </div>

      {label && status === 'ready' && (
        <p className={styles.prediction}>
          Predicted: <strong>{label}</strong>
        </p>
      )}
    </div>
  );
}
