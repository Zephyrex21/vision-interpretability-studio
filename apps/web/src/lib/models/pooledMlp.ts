import { drawModelInputCanvas } from '../image/preprocess';

export interface PooledWeights {
  schema: number;
  input: number;
  hidden: number;
  mean: number[];
  scale: number[];
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
}

// 8x8 cells, five features per cell: RGB mean and gray horizontal/vertical edge magnitude.
export function pooledFeatures(rgba: ArrayLike<number>): number[] {
  const size = 160;
  if (rgba.length !== size * size * 4) throw new Error('Expected a 160×160 RGBA crop');
  const gray = new Float64Array(size * size);
  const out = new Float64Array(320);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (rgba[i * 4] + rgba[i * 4 + 1] + rgba[i * 4 + 2]) / 765;
  }
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      const j = (Math.floor(y / 20) * 8 + Math.floor(x / 20)) * 5;
      for (let c = 0; c < 3; c++) out[j + c] += rgba[i * 4 + c] / 255;
      out[j + 3] += Math.abs(gray[i] - gray[y * size + Math.min(x + 1, size - 1)]);
      out[j + 4] += Math.abs(gray[i] - gray[Math.min(y + 1, size - 1) * size + x]);
    }
  return Array.from(out, (v) => v / 400);
}

export function pooledLogits(features: number[], w: PooledWeights): number[] {
  if (w.schema !== 1 || features.length !== w.input || w.input !== 320 || w.hidden !== 32) {
    throw new Error('Invalid pooled model dimensions');
  }
  const h = [...w.b1];
  for (let i = 0; i < w.input; i++) {
    const value = (features[i] - w.mean[i]) / w.scale[i];
    for (let j = 0; j < w.hidden; j++) h[j] += value * w.w1[i][j];
  }
  const output = [...w.b2];
  for (let j = 0; j < w.hidden; j++)
    for (let k = 0; k < output.length; k++) {
      output[k] += Math.max(0, h[j]) * w.w2[j][k];
    }
  if (output.length !== 10 || !output.every(Number.isFinite))
    throw new Error('Invalid pooled model output');
  return output;
}

let weightPromise: Promise<PooledWeights> | null = null;
export async function classifyPooled(source: HTMLImageElement) {
  weightPromise ??= fetch('/models/pooled-mlp.json')
    .then(async (response) => {
      if (!response.ok) throw new Error('Could not load pooled MLP');
      return (await response.json()) as PooledWeights;
    })
    .catch((error) => {
      weightPromise = null;
      throw error;
    });
  const weights = await weightPromise;
  const crop = drawModelInputCanvas(source);
  const ctx = crop.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');
  const logits = pooledLogits(pooledFeatures(ctx.getImageData(0, 0, 160, 160).data), weights);
  const exps = logits.map((v) => Math.exp(v - Math.max(...logits)));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / total);
}
