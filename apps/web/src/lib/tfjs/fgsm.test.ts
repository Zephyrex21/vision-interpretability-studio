import * as tf from '@tensorflow/tfjs';
import { expect, it } from 'vitest';
import { applyFgsmDirection } from './fgsm';

it('clips to pixels, enforces epsilon, and keeps the clean source unchanged', async () => {
  const image = tf.tensor4d([0.02, 0.5, 0.98], [1, 1, 1, 3]);
  const direction = tf.tensor4d([-1, 1, 1], [1, 1, 1, 3]);
  const before = tf.memory().numTensors;
  try {
    for (const eps of [0, 0.03, 0.06]) {
      const result = applyFgsmDirection(image, direction, eps);
      const data = await result.data();
      const source = await image.data();
      expect(data[1]).toBeCloseTo(0.5 + eps);
      expect(
        Math.max(...Array.from(data, (value, i) => Math.abs(value - source[i]))),
      ).toBeLessThanOrEqual(eps + 1e-6);
      expect(Array.from(data).every((v) => v >= 0 && v <= 1)).toBe(true);
      result.dispose();
    }
    expect((await image.data())[1]).toBe(0.5);
    expect(() => applyFgsmDirection(image, direction, -1)).toThrow();
    expect(tf.memory().numTensors).toBe(before);
  } finally {
    tf.dispose([image, direction]);
  }
});
