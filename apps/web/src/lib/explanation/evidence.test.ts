import { expect, it } from 'vitest';
import {
  compareEvidence,
  decisionSummary,
  modelComparisonSummary,
  planRegions,
  regionRects,
} from './evidence';
import type { RegionEvidence } from './evidence';

it('selects disjoint equal-area top and bottom cells deterministically', () => {
  const cam = Float32Array.from({ length: 25 }, (_, i) => i / 24);
  const plan = planRegions({ cam, width: 5, height: 5 })!;
  expect(plan.high).toEqual([24, 23, 22, 21, 20]);
  expect(plan.low).toEqual([4, 3, 2, 1, 0]);
  expect(plan.coverage).toBe(0.2);
  expect(regionRects(plan, plan.high, 160).reduce((a, r) => a + r.w * r.h, 0)).toBe(5120);
  expect(regionRects(plan, [24], 160)).toEqual([{ x: 128, y: 128, w: 32, h: 32 }]);
});
it('does not manufacture a ranking for flat maps and validates dimensions', () => {
  expect(planRegions({ cam: new Float32Array(25), width: 5, height: 5 })).toBeNull();
  expect(() => planRegions({ cam: new Float32Array(24), width: 5, height: 5 })).toThrow();
  expect(() => planRegions({ cam: Float32Array.from([0, NaN]), width: 2, height: 1 })).toThrow();
});
it('flags tied boundaries, chooses disjoint masks', () => {
  const cam = new Float32Array(25);
  cam[0] = 1;
  const plan = planRegions({ cam, width: 5, height: 5 })!;
  expect(plan.tiedBoundary).toBe(true);
  expect(plan.high.some((i) => plan.low.includes(i))).toBe(false);
});
it('distinguishes the selected class from the actual prediction', () => {
  const summary = decisionSummary(
    { predictedIndex: 0, predictedLabel: 'dog', confidence: 0.7, probabilities: [0.7, 0.2, 0.1] },
    ['dog', 'cat', 'bird'],
    2,
  );
  expect(summary.runner).toBe('cat');
  expect(summary.margin).toBeCloseTo(0.5);
  expect(summary.targetLabel).toBe('bird');
  expect(summary.targetScore).toBe(0.1);
  expect(summary.alternateTarget).toBe(true);
});
function evidence(high: number, low: number): RegionEvidence {
  return {
    target: 'dog',
    plan: planRegions({
      cam: Float32Array.from({ length: 25 }, (_, i) => i / 24),
      width: 5,
      height: 5,
    })!,
    original: { score: 0.7, prediction: 'dog', imageUrl: '' },
    high: { score: high, prediction: 'cat', imageUrl: '' },
    low: { score: low, prediction: 'dog', imageUrl: '' },
  };
}
it('reports contradictory, increased and nearly equal confidence effects honestly', () => {
  expect(compareEvidence(evidence(0.3, 0.65))).toMatchObject({
    comparison: 'high',
    highEffect: 'fell',
    highFlipped: true,
    lowFlipped: false,
  });
  expect(compareEvidence(evidence(0.8, 0.2))).toMatchObject({
    comparison: 'low',
    highEffect: 'rose',
  });
  expect(compareEvidence(evidence(0.701, 0.704))).toMatchObject({
    comparison: 'similar',
    highEffect: 'changed little',
  });
});
it('compares both models on the same target rather than unrelated top scores', () => {
  const summary = modelComparisonSummary(
    { predictedIndex: 0, probabilities: [0.9, 0.1] },
    { predictedIndex: 1, probabilities: [0.35, 0.65] },
    ['dog', 'cat'],
    1,
  );
  expect(summary).toMatchObject({
    agreement: false,
    firstLabel: 'dog',
    secondLabel: 'cat',
    targetLabel: 'cat',
    firstScore: 0.1,
    secondScore: 0.65,
  });
  expect(summary.gap).toBeCloseTo(-0.55);
});
