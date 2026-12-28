// Node >=22.18 native TypeScript stripping. Pure browser forward functions.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { cpus, platform } from 'node:os';
import { createHash } from 'node:crypto';
import { compactInput, compactForward } from '../src/lib/models/compactMath.ts';
import { pooledFeatures, pooledLogits } from '../src/lib/models/pooledMath.ts';

globalThis.fetch = async () => {
  throw new Error('Network access disabled for benchmark');
};
const ort = await import('onnxruntime-web/wasm');
ort.env.wasm.numThreads = 1;
const dir = resolve(process.argv[2]);
const root = new URL('../public/models/', import.meta.url);
const assetNames = ['model_gradcam.onnx', 'compact-cnn.json', 'pooled-mlp.json'];
const blobs = await Promise.all(assetNames.map((name) => readFile(new URL(name, root))));
const cnn = JSON.parse(blobs[1]),
  pooled = JSON.parse(blobs[2]);
const bytes = await readFile(resolve(dir, 'crops.rgba'));
const size = 160 * 160 * 4;
if (bytes.length % size !== 0 || bytes.length / size < 30) throw new Error('Invalid input crops');
const sample = (i) => bytes.subarray(i * size, (i + 1) * size);
const session = await ort.InferenceSession.create(new Uint8Array(blobs[0]), {
  executionProviders: ['wasm'],
});
const argmax = (v) => v.indexOf(Math.max(...v));
async function resnet(rgba) {
  const chw = new Float32Array(160 * 160 * 3);
  for (let i = 0; i < 160 * 160; i++)
    for (let c = 0; c < 3; c++) chw[c * 160 * 160 + i] = rgba[i * 4 + c] / 255;
  const input = new ort.Tensor('float32', chw, [1, 3, 160, 160]);
  let outputs;
  try {
    outputs = await session.run({ [session.inputNames[0]]: input }, ['logits']);
    return Array.from(outputs.logits.data);
  } finally {
    input.dispose();
    if (outputs) Object.values(outputs).forEach((v) => v.dispose());
  }
}
const forwardCnn = (rgba) => compactForward(compactInput(rgba), cnn).logits;
const forwardPooled = (rgba) => pooledLogits(pooledFeatures(rgba), pooled);
const runtime = {};
const result = {
  environment: {
    node: process.version,
    platform: platform(),
    cpu: cpus()[0].model,
    ort: ort.env.versions.web,
    wasmThreads: 1,
  },
  artifact: Object.fromEntries(
    assetNames.map((name, i) => [
      name,
      { bytes: blobs[i].length, sha256: createHash('sha256').update(blobs[i]).digest('hex') },
    ]),
  ),
  runtime,
  cnn_logits: [],
  pooled_logits: [],
  resnet_subset: [],
};
try {
  for (const [name, fn] of [
    ['resnet18', resnet],
    ['compact-cnn', forwardCnn],
    ['pooled-mlp', forwardPooled],
  ]) {
    for (let i = 0; i < 3; i++) await fn(sample(i));
    const times = [];
    for (let i = 0; i < 30; i++) {
      const t = performance.now();
      const logits = await fn(sample(i));
      times.push(performance.now() - t);
      if (name === 'resnet18') result.resnet_subset.push({ index: i, prediction: argmax(logits) });
    }
    times.sort((a, b) => a - b);
    runtime[name] = {
      count: 30,
      p50_ms: times[Math.ceil(times.length * 0.5) - 1],
      p95_ms: times[Math.ceil(times.length * 0.95) - 1],
    };
  }
  for (let i = 0; i < bytes.length / size; i++) {
    result.cnn_logits.push(forwardCnn(sample(i)));
    result.pooled_logits.push(forwardPooled(sample(i)));
  }
  await writeFile(resolve(dir, 'result.json'), JSON.stringify(result));
} finally {
  await session.release();
}
