import { drawModelInputCanvas } from '../image/preprocess';
import { compactInput, compactForward, compactCam, validateCompactWeights } from './compactMath';
import type { CompactWeights } from './compactMath';

let weightsPromise: Promise<CompactWeights> | null = null;
async function getWeights() {
  weightsPromise ??= fetch('/models/compact-cnn.json')
    .then(async (r) => {
      if (!r.ok) throw new Error('Could not load compact CNN');
      const weights = (await r.json()) as CompactWeights;
      validateCompactWeights(weights);
      return weights;
    })
    .catch((error) => {
      weightsPromise = null;
      throw error;
    });
  return weightsPromise;
}
export async function classifyCompact(source: HTMLImageElement, target?: number) {
  const weights = await getWeights();
  const crop = drawModelInputCanvas(source);
  const ctx = crop.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');
  const { logits, activations } = compactForward(
    compactInput(ctx.getImageData(0, 0, 160, 160).data),
    weights,
  );
  const exp = logits.map((v) => Math.exp(v - Math.max(...logits)));
  const sum = exp.reduce((a, b) => a + b, 0);
  return {
    probabilities: exp.map((v) => v / sum),
    map: target === undefined ? undefined : compactCam(activations, weights, target),
  };
}
