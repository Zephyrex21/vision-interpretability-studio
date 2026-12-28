// Local TF.js CPU pilot against the shipped model. No external network.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
globalThis.fetch = async () => {
  throw new Error('Network disabled');
};
const tf = await import('@tensorflow/tfjs');
const { fullForward } = await import('../src/lib/tfjs/model.ts');
const { fgsmDirection, applyFgsmDirection } = await import('../src/lib/tfjs/fgsm.ts');
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const dir = resolve(process.argv[2]);
const manifest = JSON.parse(await readFile(resolve(dir, 'manifest.json'), 'utf8'));
const wm = JSON.parse(await readFile(resolve(root, 'public/models/tfjs/manifest.json'), 'utf8'));
const blob = await readFile(resolve(root, 'public/models/tfjs/weights.bin'));
await tf.setBackend('cpu');
const weights = Object.fromEntries(
  wm.map((entry) => [
    entry.name,
    tf.tensor(
      new Float32Array(blob.buffer, blob.byteOffset + entry.byteOffset, entry.byteLength / 4),
      entry.shape,
    ),
  ]),
);
const epsilons = [0, 0.01, 0.03, 0.06];
const results = [];
const before = tf.memory().numTensors;
const predict = async (input) => {
  const logits = fullForward(input, weights);
  try {
    const arr = Array.from(await logits.data());
    if (!arr.every(Number.isFinite)) throw new Error('Non-finite logits');
    return arr.indexOf(Math.max(...arr));
  } finally {
    logits.dispose();
  }
};
try {
  for (const entry of manifest) {
    if (!/^input-\d+\.f32$/.test(entry.input)) throw new Error('Invalid filename');
    const data = await readFile(resolve(dir, entry.input));
    const input = tf.tensor4d(
      new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4),
      [1, 160, 160, 3],
    );
    let direction;
    try {
      const clean = await predict(input);
      const tick = performance.now();
      direction = fgsmDirection(input, weights, entry.label);
      const gradient_ms = performance.now() - tick;
      const original = await input.data();
      const cases = [];
      for (const epsilon of epsilons) {
        const perturbed = applyFgsmDirection(input, direction, epsilon);
        try {
          const vals = await perturbed.data();
          let max_linf = 0;
          for (let i = 0; i < vals.length; i++) {
            if (!Number.isFinite(vals[i]) || vals[i] < 0 || vals[i] > 1)
              throw new Error('Invalid pixels');
            max_linf = Math.max(max_linf, Math.abs(vals[i] - original[i]));
          }
          if (max_linf > epsilon + 1e-6) throw new Error('Perturbation exceeds budget');
          cases.push({
            epsilon,
            prediction: epsilon === 0 ? clean : await predict(perturbed),
            max_linf,
          });
        } finally {
          perturbed.dispose();
        }
      }
      results.push({ ...entry, clean, gradient_ms, cases });
      console.log('Processed', results.length, '/', manifest.length);
    } finally {
      direction?.dispose();
      input.dispose();
    }
  }
  const conditions = epsilons.map((epsilon, index) => {
    const n = results.length;
    const initially_correct = results.filter((x) => x.clean === x.label).length;
    const correct = results.filter((x) => x.cases[index].prediction === x.label).length;
    const flips = results.filter((x) => x.clean !== x.cases[index].prediction).length;
    const failures = results.filter(
      (x) => x.clean === x.label && x.cases[index].prediction !== x.label,
    ).length;
    return {
      epsilon,
      n,
      correct,
      accuracy: correct / n,
      prediction_flips: flips,
      flip_rate: flips / n,
      initially_correct,
      initially_correct_now_wrong: failures,
      conditional_attack_success: initially_correct ? failures / initially_correct : null,
      max_linf: Math.max(...results.map((x) => x.cases[index].max_linf)),
    };
  });
  const report = {
    method: 'Untargeted FGSM on true labels',
    backend: tf.getBackend(),
    node: process.version,
    tfjs: tf.version.tfjs,
    n: results.length,
    clean_top1_agreement_with_wasm:
      results.filter((x) => x.clean === x.wasm_prediction).length / results.length,
    tensors_before: before,
    tensors_after: tf.memory().numTensors,
    conditions,
    records: results,
    limitations: 'Ten balanced validation images, exploratory only; no independent test claim.',
  };
  await writeFile(resolve(process.argv[3]), JSON.stringify(report, null, 2) + '\n');
  console.log(conditions, 'tensors', before, tf.memory().numTensors);
  if (report.tensors_before !== report.tensors_after || report.clean_top1_agreement_with_wasm !== 1)
    process.exitCode = 1;
} finally {
  tf.dispose(Object.values(weights));
}
