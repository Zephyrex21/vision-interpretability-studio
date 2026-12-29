export function topIndex(p: readonly number[]) {
  if (!p.length || !p.every(Number.isFinite)) throw new Error('Invalid scores');
  return p.indexOf(Math.max(...p));
}
export function probabilities(logits: readonly number[]) {
  const max = logits[topIndex(logits)];
  const exp = logits.map((x) => Math.exp(x - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map((x) => x / sum);
}
export function uncertainty(p: readonly number[], threshold: number | null) {
  const index = topIndex(p);
  const confidence = p[index];
  const entropy = -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0) / Math.log(p.length);
  return { index, confidence, entropy, abstain: threshold === null || confidence < threshold };
}
export function distance(a: readonly number[], b: readonly number[]) {
  if (a.length !== b.length) throw new Error('Embedding dimensions differ');
  return Math.sqrt(a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0));
}
/** Centered PCA through the small sample Gram matrix; no large covariance allocation. */
export function projectPca(vectors: number[][]) {
  const n = vectors.length,
    d = vectors[0]?.length ?? 0;
  if (n < 2 || !d || !vectors.every((v) => v.length === d && v.every(Number.isFinite)))
    throw new Error('Invalid feature matrix');
  const mean = Array.from({ length: d }, (_, j) => vectors.reduce((s, v) => s + v[j], 0) / n);
  const centered = vectors.map((v) => v.map((x, j) => x - mean[j]));
  const gram = centered.map((a) => centered.map((b) => a.reduce((s, x, j) => s + x * b[j], 0)));
  const total = gram.reduce((s, row, i) => s + row[i], 0);
  function axis(exclude?: number[]) {
    const orth = (v: number[]) => {
      if (!exclude) return v;
      const dot = v.reduce((s, x, i) => s + x * exclude[i], 0);
      return v.map((x, i) => x - dot * exclude[i]);
    };
    // Choose a nonzero projected column; deterministic, even with degenerate variance.
    let v = orth(
      gram.reduce(
        (best, row) => (Math.hypot(...orth(row)) > Math.hypot(...orth(best)) ? row : best),
        Array(n).fill(0),
      ),
    );
    for (let k = 0; k < 80; k++) {
      const norm = Math.hypot(...v);
      if (norm < 1e-10) return { v: Array<number>(n).fill(0), lambda: 0 };
      v = v.map((x) => x / norm);
      v = orth(gram.map((row) => row.reduce((s, x, i) => s + x * v[i], 0)));
    }
    const norm = Math.hypot(...v);
    if (norm < 1e-10) return { v: Array<number>(n).fill(0), lambda: 0 };
    v = v.map((x) => x / norm);
    const lambda = Math.max(
      0,
      v.reduce((s, x, i) => s + x * gram[i].reduce((z, g, j) => z + g * v[j], 0), 0),
    );
    return { v, lambda };
  }
  const a = axis(),
    b = axis(a.v);
  return {
    points: a.v.map(
      (x, i) => [x * Math.sqrt(a.lambda), b.v[i] * Math.sqrt(b.lambda)] as [number, number],
    ),
    explained: total > 0 ? [a.lambda / total, b.lambda / total] : [0, 0],
  };
}
export function latencyStats(values: number[]) {
  if (!values.length || values.some((x) => !Number.isFinite(x) || x < 0))
    throw new Error('Invalid timings');
  const sorted = [...values].sort((a, b) => a - b);
  return {
    p50: sorted[Math.ceil(sorted.length * 0.5) - 1],
    p95: sorted[Math.ceil(sorted.length * 0.95) - 1],
    runs: sorted.length,
  };
}
