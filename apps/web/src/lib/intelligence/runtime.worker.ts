import * as ort from 'onnxruntime-web/wasm';
import { latencyStats } from './math';

const worker = globalThis as unknown as {
  onmessage: ((event: MessageEvent<Float32Array>) => void) | null;
  postMessage: (value: unknown) => void;
};
ort.env.wasm.numThreads = 1;
worker.onmessage = async (event) => {
  let session: ort.InferenceSession | undefined;
  try {
    const start = performance.now();
    session = await ort.InferenceSession.create('/models/model_gradcam.onnx', {
      executionProviders: ['wasm'],
    });
    const sessionInitMs = performance.now() - start,
      times: number[] = [];
    let logits: number[] = [];
    for (let i = 0; i < 6; i++) {
      const tensor = new ort.Tensor('float32', event.data, [1, 3, 160, 160]);
      let output: ort.InferenceSession.ReturnType | undefined;
      try {
        const now = performance.now();
        output = await session.run({ [session.inputNames[0]]: tensor }, ['logits']);
        logits = Array.from(output.logits.data as Float32Array);
        if (i) times.push(performance.now() - now);
      } finally {
        tensor.dispose();
        if (output) Object.values(output).forEach((x) => x.dispose());
      }
    }
    worker.postMessage({ timing: latencyStats(times), logits, sessionInitMs });
  } catch (e) {
    worker.postMessage({ error: e instanceof Error ? e.message : String(e) });
  } finally {
    if (session) await session.release();
  }
};
