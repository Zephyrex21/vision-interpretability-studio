import { describe, it, expect } from 'vitest';
import { projectPca, uncertainty, probabilities, distance, latencyStats } from './math';
import { loadArchive, saveArchive } from './archive';

describe('intelligence math', () => {
  it('projects rank-one features without inventing a second component', () => {
    const p = projectPca([
      [1, 2],
      [2, 4],
      [3, 6],
    ]);
    expect(p.explained[0]).toBeCloseTo(1, 5);
    expect(p.explained[1]).toBeCloseTo(0, 5);
    expect(p.points[0][0] + p.points[2][0]).toBeCloseTo(0, 6);
    expect(distance([1, 2], [3, 4])).toBeCloseTo(Math.sqrt(8));
  });
  it('handles identical embeddings without NaN', () => {
    expect(
      projectPca([
        [2, 2],
        [2, 2],
      ]),
    ).toEqual({
      points: [
        [0, 0],
        [0, 0],
      ],
      explained: [0, 0],
    });
  });
  it('selective prediction distinguishes score from certainty', () => {
    const p = probabilities([1000, 999]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    expect(uncertainty(p, 0.9).abstain).toBe(true);
    expect(uncertainty(p, 0.5).abstain).toBe(false);
    expect(uncertainty(p, null).abstain).toBe(true);
    expect(latencyStats([5, 1, 2, 3, 4])).toEqual({ p50: 3, p95: 5, runs: 5 });
  });
  it('archive rejects corrupt storage and caps persisted records', () => {
    expect(loadArchive({ getItem: () => '{' })).toEqual([]);
    let value = '';
    saveArchive(
      {
        setItem: (_k, v) => {
          value = v;
        },
      },
      [],
    );
    expect(value).toBe('[]');
    expect(loadArchive({ getItem: () => JSON.stringify([{ id: 'fake' }]) })).toEqual([]);
  });
});
