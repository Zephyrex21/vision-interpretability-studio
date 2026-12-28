import { drawModelInputCanvas } from '../image/preprocess';
import { pooledFeatures, pooledLogits } from './pooledMath';
import type { PooledWeights } from './pooledMath';
export { pooledFeatures, pooledLogits } from './pooledMath';
export type { PooledWeights } from './pooledMath';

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
