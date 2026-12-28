import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import * as tf from '@tensorflow/tfjs';
import { gradCamPlusPlusFromActivations } from './gradcamPlusPlus';
import { headForward } from './model';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

afterAll(() => tf.disposeVariables());

describe('Grad-CAM++ for a GAP/linear head', () => {
  it('matches independently evaluated higher-order weighting and releases intermediates', () => {
    const activation = tf.tensor4d([1, 5, 2, 3, 4, 1, 3, 2], [1, 2, 2, 2]);
    const grad = tf.tensor4d([0.5, 0.25, 0.5, 0.25, 0.5, 0.25, 0.5, 0.25], [1, 2, 2, 2]);
    const before = tf.memory().numTensors;
    const expectedWeights = [0.5, 0.25].map((g, k) => {
      const sum = [10, 11][k];
      return 4 * ((g * g) / (2 * g * g + sum * g ** 3)) * g;
    });
    const expected = [1, 5, 2, 3, 4, 1, 3, 2]
      .filter((_, i) => i % 2 === 0)
      .map((v, i) => v * expectedWeights[0] + [5, 3, 1, 2][i] * expectedWeights[1]);
    const min = Math.min(...expected);
    const range = Math.max(...expected) - min;
    for (let index = 0; index < 3; index++) {
      const cam = gradCamPlusPlusFromActivations(activation, grad);
      Array.from(cam.dataSync()).forEach((value, i) => {
        expect(value).toBeCloseTo((expected[i] - min) / range, 5);
      });
      cam.dispose();
      expect(tf.memory().numTensors).toBe(before);
    }
    tf.dispose([activation, grad]);
  });

  it('returns a finite zero map for non-positive gradients', () => {
    const activation = tf.ones([1, 2, 2, 1]) as tf.Tensor4D;
    const grad = tf.fill([1, 2, 2, 1], -1) as tf.Tensor4D;
    const cam = gradCamPlusPlusFromActivations(activation, grad);
    expect(Array.from(cam.dataSync())).toEqual([0, 0, 0, 0]);
    tf.dispose([activation, grad, cam]);
  });

  it('retains gradients through the linear head', () => {
    const activation = tf.ones([1, 2, 2, 1]) as tf.Tensor4D;
    const weights = { fc_kernel: tf.tensor2d([[2, 1]]), fc_bias: tf.tensor1d([0, 0]) };
    const grad = tf.grad((x) =>
      headForward(x as tf.Tensor4D, weights)
        .slice([0, 0], [1, 1])
        .asScalar(),
    )(activation);
    expect(Array.from(grad.dataSync())).toEqual([0.5, 0.5, 0.5, 0.5]);
    tf.dispose([activation, grad, ...Object.values(weights)]);
  });
});
