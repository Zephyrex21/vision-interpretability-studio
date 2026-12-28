// Local, network-disabled numerical smoke test with shipped ResNet weights.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
globalThis.fetch = async () => {
  throw new Error('Network disabled');
};
const tf = await import('@tensorflow/tfjs');
const { fullForward } = await import('../src/lib/tfjs/model.ts');
const { integratedGradients } = await import('../src/lib/tfjs/integratedGradients.ts');
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(
  await readFile(resolve(root, 'public/models/tfjs/manifest.json'), 'utf8'),
);
const blob = await readFile(resolve(root, 'public/models/tfjs/weights.bin'));
await tf.setBackend('cpu');
const weights = Object.fromEntries(
  manifest.map((entry) => [
    entry.name,
    tf.tensor(
      new Float32Array(blob.buffer, blob.byteOffset + entry.byteOffset, entry.byteLength / 4),
      entry.shape,
    ),
  ]),
);
const input = tf.fill([1, 160, 160, 3], 0.65);
const baseline = tf.fill(input.shape, 0.5);
const before = tf.memory().numTensors;
try {
  const result = await integratedGradients(
    input,
    baseline,
    (x) => tf.tidy(() => fullForward(x, weights).slice([0, 0], [1, 1]).asScalar()),
    4,
  );
  const report = {
    input: 'constant 0.65 RGB',
    baseline: 0.5,
    target: 0,
    steps: result.steps,
    score_difference: result.scoreDifference,
    signed_attribution_sum: result.attributionSum,
    absolute_residual: result.residual,
    finite: result.attribution.every(Number.isFinite),
    tensors_before: before,
    tensors_after: tf.memory().numTensors,
    limitation:
      'Synthetic input, coarse quadrature, CPU smoke test only; not dataset-level completeness evidence.',
  };
  console.log(report);
  await writeFile(resolve(process.argv[2]), JSON.stringify(report, null, 2) + '\n');
  if (!report.finite || report.tensors_before !== report.tensors_after) process.exitCode = 1;
} finally {
  tf.dispose([input, baseline, ...Object.values(weights)]);
}
