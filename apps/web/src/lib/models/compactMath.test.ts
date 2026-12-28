/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { compactInput, compactForward, compactCam, validateCompactWeights } from './compactMath';
import { supportsMethod } from './registry';

const weights = JSON.parse(readFileSync('public/models/compact-cnn.json', 'utf8'));
const fixture = JSON.parse(readFileSync('../../ml/compact_cnn/synthetic-parity.json', 'utf8'));

it('matches independent NumPy logits and class-specific CAM on an exact synthetic crop', () => {
  const rgba = Uint8Array.from(
    { length: 160 * 160 * 4 },
    (_, i) => (Math.floor(i / 640) * 7 + (Math.floor(i / 4) % 160) * 13 + (i % 4) * 29) % 256,
  );
  const { logits, activations } = compactForward(compactInput(rgba), weights);
  expect(Math.max(...logits.map((v, i) => Math.abs(v - fixture.logits[i])))).toBeLessThan(1e-4);
  const cam = compactCam(activations, weights, fixture.target);
  expect(cam.width).toBe(5);
  expect(cam.height).toBe(5);
  expect(Math.max(...cam.cam.map((v, i) => Math.abs(v - fixture.cam[i])))).toBeLessThan(1e-4);
  expect(Array.from(compactCam(new Float32Array(1200), weights, 0).cam)).toEqual(Array(25).fill(0));
});

it('validates artifact dimensions and restricts incompatible explanation methods', () => {
  expect(() => validateCompactWeights({ ...weights, size: 20 })).toThrow();
  expect(() => compactCam(new Float32Array(1200), weights, -1)).toThrow();
  expect(supportsMethod('compact-cnn', 'gradcam')).toBe(true);
  expect(supportsMethod('compact-cnn', 'ig')).toBe(false);
});
