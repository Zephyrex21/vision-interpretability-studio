import * as tf from '@tensorflow/tfjs';
import { fullForward } from './model.ts';
import type { WeightMap } from './model.ts';

const NUM_CLASSES = 10;

/** Untargeted gradient sign of cross-entropy at the unmodified image. */
export function fgsmDirection(
  pixelValues: tf.Tensor4D,
  w: WeightMap,
  targetLabelIdx: number,
): tf.Tensor4D {
  if (!Number.isInteger(targetLabelIdx) || targetLabelIdx < 0 || targetLabelIdx >= NUM_CLASSES) {
    throw new Error('Invalid target index');
  }
  return tf.tidy(() => {
    const lossFn = (x: tf.Tensor) => {
      const logits = fullForward(x as tf.Tensor4D, w);
      return tf.losses
        .softmaxCrossEntropy(tf.oneHot([targetLabelIdx], NUM_CLASSES), logits)
        .asScalar();
    };
    return tf.sign(tf.grad(lossFn)(pixelValues)) as tf.Tensor4D;
  });
}

/** Reuse the clean-image gradient for every epsilon; never accumulate perturbations. */
export function applyFgsmDirection(
  pixels: tf.Tensor4D,
  direction: tf.Tensor4D,
  epsilon: number,
): tf.Tensor4D {
  if (!Number.isFinite(epsilon) || epsilon < 0 || epsilon > 1) {
    throw new Error('Epsilon must be between 0 and 1');
  }
  if (pixels.shape.join(',') !== direction.shape.join(','))
    throw new Error('Gradient shape mismatch');
  return tf.tidy(() => tf.clipByValue(pixels.add(direction.mul(epsilon)), 0, 1) as tf.Tensor4D);
}

/** One-shot helper; returned tensor is owned by the caller. */
export function fgsmAttack(
  pixelValues: tf.Tensor4D,
  w: WeightMap,
  targetLabelIdx: number,
  epsilon: number,
): tf.Tensor4D {
  if (!Number.isFinite(epsilon) || epsilon < 0 || epsilon > 1) {
    throw new Error('Epsilon must be between 0 and 1');
  }
  if (epsilon === 0) return pixelValues.clone();
  return tf.tidy(() =>
    applyFgsmDirection(pixelValues, fgsmDirection(pixelValues, w, targetLabelIdx), epsilon),
  );
}
