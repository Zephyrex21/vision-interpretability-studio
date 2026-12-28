// Reuse identical preprocessed CHW float32 inputs from evaluate.py.
// Node >=22.18 (native TypeScript stripping); no network/model downloads.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

globalThis.fetch = async () => {
  throw new Error('Network access is disabled for evaluation');
};
const tf = await import('@tensorflow/tfjs');
const { fullForward } = await import('../src/lib/tfjs/model.ts');
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const inputDir = resolve(process.argv[2]);
const outputPath = resolve(process.argv[3]);
const manifest = JSON.parse(await readFile(resolve(inputDir, 'manifest.json'), 'utf8'));
if (!manifest.length) throw new Error('No parity inputs');
await tf.setBackend('cpu');
const weightManifest = JSON.parse(
  await readFile(resolve(root, 'public/models/tfjs/manifest.json'), 'utf8'),
);
const blob = await readFile(resolve(root, 'public/models/tfjs/weights.bin'));
const weights = Object.fromEntries(
  weightManifest.map((entry) => [
    entry.name,
    tf.tensor(
      new Float32Array(blob.buffer, blob.byteOffset + entry.byteOffset, entry.byteLength / 4),
      entry.shape,
      'float32',
    ),
  ]),
);
const before = tf.memory().numTensors;
const results = [];
let sum = 0;
let values = 0;
const argmax = (v) => v.indexOf(Math.max(...v));
try {
  for (const item of manifest) {
    if (!/^input-\d+\.f32$/.test(item.input)) throw new Error('Invalid input filename');
    const data = await readFile(resolve(inputDir, item.input));
    const input = tf.tidy(() =>
      tf
        .tensor4d(
          new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4),
          [1, 3, 160, 160],
        )
        .transpose([0, 2, 3, 1]),
    );
    let logits;
    try {
      logits = fullForward(input, weights);
      const actual = Array.from(await logits.data());
      if (actual.length !== item.logits.length || !actual.every(Number.isFinite))
        throw new Error('Invalid logits');
      const errors = actual.map((x, index) => Math.abs(x - item.logits[index]));
      sum += errors.reduce((a, b) => a + b, 0);
      values += errors.length;
      results.push({
        path: item.path,
        max_absolute_logit_error: Math.max(...errors),
        top1_agreement: argmax(actual) === argmax(item.logits),
      });
    } finally {
      input.dispose();
      logits?.dispose();
    }
  }
  const report = {
    count: results.length,
    node: process.version,
    tfjs: tf.version.tfjs,
    backend: tf.getBackend(),
    max_absolute_logit_error: Math.max(...results.map((x) => x.max_absolute_logit_error)),
    mean_absolute_logit_error: sum / values,
    top1_agreement: results.filter((x) => x.top1_agreement).length / results.length,
    tensors_before: before,
    tensors_after: tf.memory().numTensors,
    records: results,
    limitations: 'Identical preprocessed inputs only; not a browser/PIL pixel-parity check.',
  };
  await writeFile(outputPath, JSON.stringify(report, null, 2) + '\n');
  console.log(report);
  if (
    report.max_absolute_logit_error > 1e-4 ||
    report.top1_agreement !== 1 ||
    report.tensors_before !== report.tensors_after
  )
    process.exitCode = 1;
} finally {
  tf.dispose(Object.values(weights));
}
