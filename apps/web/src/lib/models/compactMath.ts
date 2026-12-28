import type { GradCamResult } from '../onnx/inference';

export interface CompactWeights {
  schema: number;
  size: number;
  channels: number[];
  weights: number[][];
}

export function compactInput(rgba: ArrayLike<number>): Float32Array {
  if (rgba.length !== 160 * 160 * 4) throw new Error('Expected 160×160 RGBA crop');
  const out = new Float32Array(40 * 40 * 3);
  // Identical RGB block averaging (4×4) and [-1, 1] normalization as training.
  for (let y = 0; y < 40; y++)
    for (let x = 0; x < 40; x++)
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let dy = 0; dy < 4; dy++)
          for (let dx = 0; dx < 4; dx++) sum += rgba[((y * 4 + dy) * 160 + x * 4 + dx) * 4 + c];
        out[(y * 40 + x) * 3 + c] = sum / 2040 - 1;
      }
  return out;
}

export function validateCompactWeights(w: CompactWeights) {
  const sizes = [324, 12, 2592, 24, 10368, 48, 480, 10];
  if (
    w.schema !== 1 ||
    w.size !== 40 ||
    w.channels.join(',') !== '3,12,24,48' ||
    w.weights.length !== sizes.length ||
    !w.weights.every((a, i) => a.length === sizes[i] && a.every(Number.isFinite))
  ) {
    throw new Error('Invalid compact CNN weights');
  }
}

export function compactForward(input: Float32Array, w: CompactWeights) {
  validateCompactWeights(w);
  if (input.length !== 40 * 40 * 3) throw new Error('Invalid CNN input');
  let activations = input;
  let size = 40;
  for (let layer = 0; layer < 3; layer++) {
    const cin = w.channels[layer],
      cout = w.channels[layer + 1];
    const kernel = w.weights[2 * layer],
      bias = w.weights[2 * layer + 1];
    const nextSize = size / 2;
    const next = new Float32Array(nextSize * nextSize * cout);
    for (let y = 0; y < nextSize; y++)
      for (let x = 0; x < nextSize; x++) {
        const offset = (y * nextSize + x) * cout;
        const cell = new Float64Array(bias);
        for (let dy = 0; dy < 3; dy++) {
          const sy = y * 2 + dy - 1;
          if (sy < 0 || sy >= size) continue;
          for (let dx = 0; dx < 3; dx++) {
            const sx = x * 2 + dx - 1;
            if (sx < 0 || sx >= size) continue;
            for (let ic = 0; ic < cin; ic++) {
              const value = activations[(sy * size + sx) * cin + ic];
              const k = ((dy * 3 + dx) * cin + ic) * cout;
              for (let oc = 0; oc < cout; oc++) cell[oc] += value * kernel[k + oc];
            }
          }
        }
        for (let oc = 0; oc < cout; oc++) next[offset + oc] = Math.max(0, cell[oc]);
      }
    activations = next;
    size = nextSize;
  }
  const logits = [...w.weights[7]];
  for (let i = 0; i < 25; i++)
    for (let c = 0; c < 48; c++)
      for (let k = 0; k < 10; k++)
        logits[k] += (activations[i * 48 + c] * w.weights[6][c * 10 + k]) / 25;
  if (!logits.every(Number.isFinite)) throw new Error('Invalid CNN output');
  return { logits, activations };
}

export function compactCam(
  activations: Float32Array,
  w: CompactWeights,
  target: number,
): GradCamResult {
  if (!Number.isInteger(target) || target < 0 || target >= 10 || activations.length !== 25 * 48)
    throw new Error('Invalid CNN explanation target');
  const cam = new Float32Array(25);
  for (let i = 0; i < cam.length; i++) {
    let value = 0;
    for (let c = 0; c < 48; c++) value += activations[i * 48 + c] * w.weights[6][c * 10 + target];
    cam[i] = Math.max(0, value);
  }
  const max = Math.max(...cam),
    min = Math.min(...cam);
  if (max - min > 1e-12) for (let i = 0; i < cam.length; i++) cam[i] = (cam[i] - min) / (max - min);
  else cam.fill(0);
  return { cam, width: 5, height: 5 };
}
