import * as tf from '@tensorflow/tfjs';
import { expect, it } from 'vitest';
import { integratedGradients } from './integratedGradients';

it('exactly recovers signed linear contributions and completeness', async () => {
  const x = tf.tensor1d([3, 5]);
  const baseline = tf.tensor1d([1, 1]);
  const weights = tf.tensor1d([2, -3]);
  const before = tf.memory().numTensors;
  try {
    const result = await integratedGradients(x, baseline, (v) => tf.sum(v.mul(weights)), 8);
    expect(Array.from(result.attribution)).toEqual([4, -12]);
    expect(result.scoreDifference).toBe(-8);
    expect(result.residual).toBeCloseTo(0);
    expect(tf.memory().numTensors).toBe(before);
  } finally {
    tf.dispose([x, baseline, weights]);
  }
});

it('integrates a quadratic score and handles equal input/baseline', async () => {
  const x = tf.tensor1d([2, 3]);
  const zero = tf.zerosLike(x);
  try {
    const result = await integratedGradients(x, zero, (v) => v.square().sum(), 8);
    expect(result.attributionSum).toBeCloseTo(13);
    expect(result.residual).toBeCloseTo(0);
    const same = await integratedGradients(x, x, (v) => v.square().sum(), 2);
    expect(same.attributionSum).toBe(0);
  } finally {
    tf.dispose([x, zero]);
  }
});

it('cancels between steps and disposes temporary tensors', async () => {
  const x = tf.tensor1d([1, 2]);
  const zero = tf.zerosLike(x);
  const controller = new AbortController();
  const before = tf.memory().numTensors;
  try {
    await expect(
      integratedGradients(
        x,
        zero,
        (v) => v.sum(),
        8,
        controller.signal,
        () => controller.abort(),
      ),
    ).rejects.toThrow();
    expect(tf.memory().numTensors).toBe(before);
  } finally {
    tf.dispose([x, zero]);
  }
});
