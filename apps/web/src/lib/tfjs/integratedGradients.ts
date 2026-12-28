import * as tf from '@tensorflow/tfjs';

export interface IntegratedGradientsResult {
  attribution: Float32Array;
  scoreDifference: number;
  attributionSum: number;
  residual: number;
  steps: number;
}

/** Trapezoidal integration along the straight path from baseline to input.
 * Integrate a scalar logit (not softmax) and retain signed contributions
 * for the completeness check. Only a single gradient is held per step.
 */
export async function integratedGradients(
  input: tf.Tensor,
  baseline: tf.Tensor,
  score: (x: tf.Tensor) => tf.Scalar,
  steps: number,
  signal?: AbortSignal,
  onProgress?: (completed: number, total: number) => void,
): Promise<IntegratedGradientsResult> {
  if (!Number.isInteger(steps) || steps < 2 || steps > 128) throw new Error('Invalid step count');
  if (input.shape.join(',') !== baseline.shape.join(','))
    throw new Error('Baseline shape mismatch');
  const delta = tf.sub(input, baseline);
  const gradient = tf.grad(score);
  const accum = new Float64Array(input.size);
  async function scalarAt(x: tf.Tensor) {
    const value = tf.tidy(() => score(x));
    try {
      return (await value.data())[0];
    } finally {
      value.dispose();
    }
  }
  try {
    signal?.throwIfAborted();
    const scoreDifference = (await scalarAt(input)) - (await scalarAt(baseline));
    for (let i = 0; i <= steps; i++) {
      signal?.throwIfAborted();
      const g = tf.tidy(() => gradient(baseline.add(delta.mul(i / steps))));
      try {
        const values = await g.data();
        const weight = i === 0 || i === steps ? 0.5 : 1;
        for (let j = 0; j < accum.length; j++) accum[j] += values[j] * weight;
      } finally {
        g.dispose();
      }
      onProgress?.(i + 1, steps + 1);
      // Yield to the UI between steps so cancellation is actionable.
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
    signal?.throwIfAborted();
    const difference = await delta.data();
    const attribution = Float32Array.from(accum, (v, i) => (v * difference[i]) / steps);
    const attributionSum = attribution.reduce((a, b) => a + b, 0);
    if (!Number.isFinite(scoreDifference) || !Number.isFinite(attributionSum)) {
      throw new Error('Non-finite integrated gradients');
    }
    return {
      attribution,
      scoreDifference,
      attributionSum,
      residual: Math.abs(scoreDifference - attributionSum),
      steps,
    };
  } finally {
    delta.dispose();
  }
}

export async function explainIntegratedGradients(
  source: HTMLImageElement,
  target: number,
  steps: number,
  signal?: AbortSignal,
  onProgress?: (completed: number, total: number) => void,
) {
  const { getWeights, fullForward } = await import('./model');
  const { imageToTensorNHWC } = await import('./preprocess');
  const weights = await getWeights();
  signal?.throwIfAborted();
  const input = imageToTensorNHWC(source);
  const baseline = tf.fill(input.shape, 0.5);
  try {
    const result = await integratedGradients(
      input,
      baseline,
      (x) =>
        tf.tidy(() =>
          fullForward(x as tf.Tensor4D, weights)
            .slice([0, target], [1, 1])
            .asScalar(),
        ),
      steps,
      signal,
      onProgress,
    );
    const [, height, width] = input.shape;
    const cam = new Float32Array(height * width);
    let max = 0;
    for (let i = 0; i < cam.length; i++) {
      cam[i] =
        Math.abs(result.attribution[i * 3]) +
        Math.abs(result.attribution[i * 3 + 1]) +
        Math.abs(result.attribution[i * 3 + 2]);
      max = Math.max(max, cam[i]);
    }
    if (max > 0) for (let i = 0; i < cam.length; i++) cam[i] /= max;
    return { ...result, map: { cam, height, width } };
  } finally {
    input.dispose();
    baseline.dispose();
  }
}
