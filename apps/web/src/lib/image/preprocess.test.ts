import { describe, expect, it } from 'vitest';
import { evaluationCrop } from './preprocess';

describe('training-aligned evaluation geometry', () => {
  it('uses the notebook 182-to-160 crop even for a square source', () => {
    expect(evaluationCrop(182, 182)).toEqual({ x: 11, y: 11, width: 160, height: 160 });
  });
  it('maps landscape and portrait resize/crop coordinates', () => {
    expect(evaluationCrop(364, 182)).toEqual({ x: 102, y: 11, width: 160, height: 160 });
    expect(evaluationCrop(182, 364)).toEqual({ x: 11, y: 102, width: 160, height: 160 });
  });
  it('matches Python half-even centering on an odd resized edge', () => {
    expect(evaluationCrop(183, 182).x).toBe(12);
    expect(evaluationCrop(185, 182).x).toBe(12);
  });
  it('rejects invalid sources', () => {
    expect(() => evaluationCrop(0, 182)).toThrow('Invalid image dimensions');
  });
});
