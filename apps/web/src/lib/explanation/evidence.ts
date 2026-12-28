import type { ClassificationResult, GradCamResult } from '../onnx/inference';

export interface RegionPlan {
  width: number;
  height: number;
  high: number[];
  low: number[];
  coverage: number;
  tiedBoundary: boolean;
}

export function planRegions(map: GradCamResult): RegionPlan | null {
  const { cam, width, height } = map;
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < 1 ||
    height < 1 ||
    cam.length !== width * height ||
    cam.length < 2 ||
    !cam.every((v) => Number.isFinite(v) && v >= 0 && v <= 1)
  ) {
    throw new Error('Invalid activation map');
  }
  const indices = Array.from(cam.keys()).sort((a, b) => cam[b] - cam[a] || a - b);
  if (cam[indices[0]] - cam[indices[indices.length - 1]] < 1e-6) return null;
  const count = Math.max(1, Math.floor(indices.length * 0.2));
  const high = indices.slice(0, count);
  const low = indices.slice(-count);
  return {
    width,
    height,
    high,
    low,
    coverage: count / indices.length,
    tiedBoundary:
      cam[indices[count - 1]] === cam[indices[count]] ||
      cam[indices[indices.length - count - 1]] === cam[indices[indices.length - count]],
  };
}

export function regionRects(plan: RegionPlan, cells: number[], size: number) {
  if (!Number.isInteger(size) || size <= 0 || size % plan.width || size % plan.height) {
    throw new Error('Region grid must divide the crop exactly');
  }
  const w = size / plan.width,
    h = size / plan.height;
  return cells.map((i) => {
    if (!Number.isInteger(i) || i < 0 || i >= plan.width * plan.height)
      throw new Error('Invalid cell');
    return { x: (i % plan.width) * w, y: Math.floor(i / plan.width) * h, w, h };
  });
}

export function percent(score: number) {
  return `${(score * 100).toFixed(1)}%`;
}
export function points(delta: number) {
  return `${(Math.abs(delta) * 100).toFixed(1)} pp`;
}

export function decisionSummary(
  classification: ClassificationResult,
  labels: string[],
  target: number,
) {
  const sorted = classification.probabilities.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
  const runner = sorted[1];
  return {
    prediction: classification.predictedLabel,
    runner: labels[runner.i],
    runnerScore: runner.p,
    margin: sorted[0].p - runner.p,
    targetLabel: labels[target],
    targetScore: classification.probabilities[target],
    alternateTarget: target !== classification.predictedIndex,
  };
}

export interface RegionObservation {
  score: number;
  prediction: string;
  imageUrl: string;
}
export interface RegionEvidence {
  plan: RegionPlan;
  target: string;
  original: RegionObservation;
  high: RegionObservation;
  low: RegionObservation;
}

export function compareEvidence(evidence: RegionEvidence) {
  const highDrop = evidence.original.score - evidence.high.score;
  const lowDrop = evidence.original.score - evidence.low.score;
  const gap = highDrop - lowDrop;
  const tolerance = 0.005; // 0.5 percentage points: avoid narrating tiny numerical changes as meaningful.
  const highEffect =
    highDrop > tolerance ? 'fell' : highDrop < -tolerance ? 'rose' : 'changed little';
  const comparison = gap > tolerance ? 'high' : gap < -tolerance ? 'low' : 'similar';
  return {
    highDrop,
    lowDrop,
    gap,
    highEffect,
    comparison,
    highFlipped: evidence.high.prediction !== evidence.original.prediction,
    lowFlipped: evidence.low.prediction !== evidence.original.prediction,
  };
}

export function modelComparisonSummary(
  first: { predictedIndex: number; probabilities: number[] },
  second: { predictedIndex: number; probabilities: number[] },
  labels: string[],
  target: number,
) {
  const firstScore = first.probabilities[target],
    secondScore = second.probabilities[target];
  return {
    agreement: first.predictedIndex === second.predictedIndex,
    firstLabel: labels[first.predictedIndex],
    secondLabel: labels[second.predictedIndex],
    targetLabel: labels[target],
    firstScore,
    secondScore,
    gap: firstScore - secondScore,
  };
}
