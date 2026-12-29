import { latencyStats, topIndex } from './math';
import { getSession, ort } from '../onnx/session';
import { drawModelInputCanvas, modelCanvasToTensor } from '../onnx/preprocess';

export async function profileRuntime(
  source: HTMLImageElement,
  tryGpu: boolean,
  tryWorker: boolean,
  signal: AbortSignal,
  progress: (s: string) => void,
) {
  const crop = drawModelInputCanvas(source);
  async function measure(session: ort.InferenceSession) {
    const times: number[] = [];
    let logits: number[] = [];
    for (let i = 0; i < 6; i++) {
      signal.throwIfAborted();
      const tensor = modelCanvasToTensor(crop);
      let result: ort.InferenceSession.ReturnType | undefined;
      try {
        const start = performance.now();
        result = await session.run({ [session.inputNames[0]]: tensor }, ['logits']);
        const current = Array.from(result.logits.data as Float32Array);
        if (!current.every(Number.isFinite)) throw new Error('Invalid logits');
        if (i > 0) times.push(performance.now() - start);
        logits = current;
      } finally {
        tensor.dispose();
        if (result) Object.values(result).forEach((t) => t.dispose());
      }
    }
    return { timing: latencyStats(times), logits };
  }
  progress('Measuring warm WASM');
  const init = performance.now();
  const wasmSession = await getSession();
  const sessionWaitMs = performance.now() - init;
  const wasm = await measure(wasmSession);
  let gpu: null | {
    timing: ReturnType<typeof latencyStats>;
    maxLogitError: number;
    sameTop1: boolean;
    sessionInitMs: number;
  } = null;
  let gpuStatus = tryGpu ? 'GPU not available' : 'Not requested';
  if (tryGpu && 'gpu' in navigator) {
    let session: ort.InferenceSession | undefined;
    try {
      progress('Initializing experimental WebGPU provider');
      const webgpu = await import('onnxruntime-web/webgpu');
      webgpu.env.wasm.numThreads = 1;
      const start = performance.now();
      session = await webgpu.InferenceSession.create('/models/model_gradcam.onnx', {
        executionProviders: ['webgpu'],
      });
      const sessionInitMs = performance.now() - start;
      const measured = await measure(session);
      gpu = {
        timing: measured.timing,
        maxLogitError: Math.max(...measured.logits.map((x, i) => Math.abs(x - wasm.logits[i]))),
        sameTop1: topIndex(measured.logits) === topIndex(wasm.logits),
        sessionInitMs,
      };
      gpuStatus =
        'WebGPU requested; operator fallback may occur. Compare actual measured latency, not provider name.';
    } catch (error) {
      signal.throwIfAborted();
      gpuStatus =
        'WebGPU unavailable or failed: ' + (error instanceof Error ? error.message : String(error));
    } finally {
      if (session) await session.release();
    }
  }
  let workerStatus = tryWorker ? 'Worker not available' : 'Not requested';
  let workerResult: null | {
    timing: ReturnType<typeof latencyStats>;
    maxLogitError: number;
    sameTop1: boolean;
    sessionInitMs: number;
  } = null;
  if (tryWorker && typeof Worker !== 'undefined') {
    progress('Measuring isolated WASM worker');
    const tensor = modelCanvasToTensor(crop);
    const pixels = new Float32Array(tensor.data as Float32Array);
    tensor.dispose();
    let instance: Worker | undefined;
    try {
      const worker = new Worker(new URL('./runtime.worker.ts', import.meta.url), {
        type: 'module',
      });
      instance = worker;
      const result = await new Promise<{
        timing: ReturnType<typeof latencyStats>;
        logits: number[];
        sessionInitMs: number;
      }>((resolve, reject) => {
        const abort = () => {
          clean();
          reject(new DOMException('Cancelled', 'AbortError'));
        };
        const clean = () => {
          clearTimeout(timer);
          signal.removeEventListener('abort', abort);
        };
        const timer = setTimeout(() => {
          clean();
          reject(new Error('Worker benchmark timed out'));
        }, 90000);
        signal.addEventListener('abort', abort, { once: true });
        worker.onmessage = (event) => {
          clean();
          if (event.data.error) reject(new Error(event.data.error));
          else resolve(event.data);
        };
        worker.onerror = (event) => {
          clean();
          reject(new Error(event.message || 'Worker failed'));
        };
        if (signal.aborted) {
          clean();
          abort();
          return;
        }
        worker.postMessage(pixels, [pixels.buffer]);
      });
      signal.throwIfAborted();
      workerResult = {
        timing: result.timing,
        maxLogitError: Math.max(...result.logits.map((x, i) => Math.abs(x - wasm.logits[i]))),
        sameTop1: topIndex(result.logits) === topIndex(wasm.logits),
        sessionInitMs: result.sessionInitMs,
      };
      workerStatus =
        'WASM inference ran in an isolated worker. Session initialization is measured separately.';
    } catch (e) {
      signal.throwIfAborted();
      workerStatus = 'Worker failed: ' + (e instanceof Error ? e.message : String(e));
    } finally {
      instance?.terminate();
    }
  }
  signal.throwIfAborted();
  return {
    wasm: wasm.timing,
    sessionWaitMs,
    gpu,
    gpuStatus,
    worker: workerResult,
    workerStatus,
    navigator: navigator.userAgent,
    protocol:
      'one identical crop, 1 warmup + 5 timed logits-only forwards each; excludes image decode and tensor creation; no memory or speedup claim',
  };
}
