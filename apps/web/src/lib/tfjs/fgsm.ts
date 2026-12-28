import * as tf from '@tensorflow/tfjs';
import { fullForward } from './model';
import type { WeightMap } from './model';

const NUM_CLASSES = 10;

/**
 * Fast Gradient Sign Method — a real gradient of the loss with respect to
 * every input pixel, computed via `tf.grad`, not an approximation. This is
 * the thing plain ONNX Runtime Web genuinely cannot do (no backprop), and
 * the whole reason this TF.js port exists.
 *
 * `pixelValues`: [1, H, W, 3] in [0, 1]. `trueLabelIdx`: the class index to
 * treat as ground truth for the loss (usually the model's own current
 * prediction, since a real photo has no ground-truth label to attack
 * against). Returns the perturbed image, still clamped to [0, 1].
 */
export function fgsmAttack(
  pixelValues: tf.Tensor4D,
  w: WeightMap,
  targetLabelIdx: number,
  epsilon: number,
): tf.Tensor4D {
  if (!Number.isFinite(epsilon) || epsilon < 0 || epsilon > 1) {
    throw new Error('Epsilon must be between 0 and 1');
  }
  return tf.tidy(() => {
    const lossFn = (x: tf.Tensor) => {
      const logits = fullForward(x as tf.Tensor4D, w);
      const oneHot = tf.oneHot([targetLabelIdx], NUM_CLASSES);
      return tf.losses.softmaxCrossEntropy(oneHot, logits).asScalar();
    };
    const grad = tf.grad(lossFn)(pixelValues);
    return tf.clipByValue(tf.add(pixelValues, tf.mul(tf.sign(grad), epsilon)), 0, 1) as tf.Tensor4D;
  });
}
