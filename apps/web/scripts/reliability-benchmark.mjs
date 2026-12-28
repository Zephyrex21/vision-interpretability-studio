// Node >=22.18; execute the exact browser pixel transforms and shipped ONNX model.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import {
  modifyPixels,
  LEVELS,
  strengthLabel,
  uncertainty,
} from '../src/lib/explanation/counterfactual.ts';
globalThis.fetch = async () => {
  throw new Error('Network disabled');
};
const ort = await import('onnxruntime-web/wasm');
ort.env.wasm.numThreads = 1;
const root = resolve(process.argv[2]);
const data = await readFile(resolve(root, 'crops.rgba'));
const size = 160 * 160 * 4;
if (data.length % size !== 0 || data.length === 0) throw new Error('Unexpected crop bytes');
const model = await readFile(new URL('../public/models/model_gradcam.onnx', import.meta.url));
const session = await ort.InferenceSession.create(new Uint8Array(model), {
  executionProviders: ['wasm'],
});
const modes = [
  { mode: 'clean', strength: 0, label: 'Clean' },
  ...['darken', 'blur', 'pixelate'].flatMap((mode) =>
    LEVELS.map((strength) => ({ mode, strength, label: strengthLabel(mode, strength) })),
  ),
];
try {
  for (const condition of modes) {
    condition.predictions = [];
    for (let i = 0; i < data.length / size; i++) {
      const original = new Uint8ClampedArray(data.subarray(i * size, (i + 1) * size));
      const rgba =
        condition.mode === 'clean'
          ? original
          : modifyPixels(original, condition.mode, condition.strength);
      const chw = new Float32Array(160 * 160 * 3);
      for (let j = 0; j < 160 * 160; j++)
        for (let c = 0; c < 3; c++) chw[c * 160 * 160 + j] = rgba[j * 4 + c] / 255;
      const input = new ort.Tensor('float32', chw, [1, 3, 160, 160]);
      let outputs;
      try {
        outputs = await session.run({ [session.inputNames[0]]: input }, ['logits']);
        const logits = Array.from(outputs.logits.data);
        const e = logits.map((x) => Math.exp(x - Math.max(...logits)));
        const total = e.reduce((a, b) => a + b, 0);
        const probabilities = e.map((x) => x / total);
        condition.predictions.push({
          prediction: probabilities.indexOf(Math.max(...probabilities)),
          probabilities,
          ...uncertainty(probabilities),
        });
      } finally {
        input.dispose();
        if (outputs) Object.values(outputs).forEach((o) => o.dispose());
      }
    }
    console.log(condition.mode, condition.strength, 'complete');
  }
  await writeFile(
    resolve(root, 'result.json'),
    JSON.stringify({ node: process.version, ort: ort.env.versions.web, conditions: modes }),
  );
} finally {
  await session.release();
}
