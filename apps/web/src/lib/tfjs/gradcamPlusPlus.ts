import * as tf from '@tensorflow/tfjs';
import { featuresForward } from './model';
import type { WeightMap } from './model';

export interface GradCamPlusPlusResult {
  cam: Float32Array;
  height: number;
  width: number;
}

/**
 * For GAP + linear logits, derivatives of exp(logit) are proportional to
 * g, g², g³ (g = d(logit)/d(activation)). The common exponential factor
 * cancels in normalized maps. Positive gradients alone contribute, so
 * alpha = 1 / (2 + sum(activation) * g) avoids near-zero square/cube division.
 */
export function gradCamPlusPlusFromActivations(
  activation: tf.Tensor4D,
  gradient: tf.Tensor4D,
): tf.Tensor3D {
  return tf.tidy(() => {
    const positive = tf.relu(gradient);
    const denominator = tf.add(2, tf.mul(tf.sum(activation, [1, 2], true), positive));
    const weights = tf.sum(tf.div(positive, denominator), [1, 2]);
    const cam = tf.relu(tf.sum(tf.mul(activation, weights.reshape([1, 1, 1, -1])), [3]));
    const min = tf.min(cam);
    const range = tf.maximum(tf.sub(tf.max(cam), min), 1e-8);
    return tf.div(tf.sub(cam, min), range) as tf.Tensor3D;
  });
}

export async function gradCamPlusPlus(
  pixelValues: tf.Tensor4D,
  w: WeightMap,
  classIdx: number,
): Promise<GradCamPlusPlusResult> {
  const camTensor = tf.tidy(() => {
    const activation = featuresForward(pixelValues, w);
    const gradFn = tf.grad((act: tf.Tensor) => {
      const pooled = tf.mean(act as tf.Tensor4D, [1, 2]) as tf.Tensor2D;
      const logits = tf.add(
        tf.matMul(pooled, w['fc_kernel'] as tf.Tensor2D),
        w['fc_bias'] as tf.Tensor1D,
      ) as tf.Tensor2D;
      return tf.slice(logits, [0, classIdx], [1, 1]).asScalar();
    });
    const gradient = gradFn(activation) as tf.Tensor4D;
    return gradCamPlusPlusFromActivations(activation, gradient);
  });
  try {
    const [, height, width] = camTensor.shape;
    const cam = (await camTensor.data()) as Float32Array;
    return { cam, height, width };
  } finally {
    camTensor.dispose();
  }
}
