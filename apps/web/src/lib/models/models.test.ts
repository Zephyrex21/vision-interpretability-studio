/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { pooledFeatures, pooledLogits } from './pooledMlp';
import { MODELS, supportsMethod } from './registry';

it('uses the common label space and reports unsupported explanations', () => {
  expect(supportsMethod('resnet18', 'ig')).toBe(true);
  expect(supportsMethod('pooled-mlp', 'gradcam')).toBe(false);
  expect(MODELS['pooled-mlp'].methods).toEqual([]);
});

it('extracts correct pooled features for a constant RGB image', () => {
  const rgba = Uint8Array.from({ length: 160 * 160 * 4 }, (_, i) => [255, 128, 0, 255][i % 4]);
  const features = pooledFeatures(rgba);
  expect(features).toHaveLength(320);
  for (let i = 0; i < 320; i += 5) {
    expect(features[i]).toBeCloseTo(1);
    expect(features[i + 1]).toBeCloseTo(128 / 255);
    expect(features.slice(i + 2, i + 5)).toEqual([0, 0, 0]);
  }
});

it('matches independent Python-exported logits on five real-image feature vectors', () => {
  const weights = JSON.parse(readFileSync('public/models/pooled-mlp.json', 'utf8'));
  const report = JSON.parse(readFileSync('../../ml/baseline/results.json', 'utf8'));
  for (const fixture of report.parity) {
    const actual = pooledLogits(fixture.features, weights);
    expect(Math.max(...actual.map((v, i) => Math.abs(v - fixture.logits[i])))).toBeLessThan(1e-4);
    expect(actual.indexOf(Math.max(...actual))).toBe(
      fixture.logits.indexOf(Math.max(...fixture.logits)),
    );
  }
});
