/** Deterministic pixel transforms shared by the browser and offline evaluation. */
export const GRID = 5;
export const CROP_SIZE = 160;
export const LEVELS = [1, 2, 3] as const;
export type Strength = (typeof LEVELS)[number];
export type ChangeMode = 'mask' | 'darken' | 'blur' | 'pixelate';
export const CHANGE_MODES: { id: ChangeMode; label: string; description: string }[] = [
  { id: 'mask', label: 'Hide regions', description: 'Cover selected regions with neutral gray.' },
  { id: 'darken', label: 'Darken', description: 'Reduce brightness across the whole crop.' },
  { id: 'blur', label: 'Blur', description: 'Remove fine visual detail across the crop.' },
  {
    id: 'pixelate',
    label: 'Pixelate',
    description: 'Replace small blocks with their average color.',
  },
];
export function strengthLabel(mode: ChangeMode, strength: Strength) {
  switch (mode) {
    case 'mask':
      return ['33% gray', '67% gray', '100% gray'][strength - 1];
    case 'darken':
      return ['80% brightness', '60% brightness', '40% brightness'][strength - 1];
    case 'blur':
      return ['1 px radius', '3 px radius', '5 px radius'][strength - 1];
    case 'pixelate':
      return ['4 px blocks', '8 px blocks', '16 px blocks'][strength - 1];
  }
}
export function modifyPixels(
  source: Uint8ClampedArray,
  mode: ChangeMode,
  strength: Strength,
  cells: number[] = [],
) {
  const size = CROP_SIZE;
  if (
    source.length !== size * size * 4 ||
    !LEVELS.includes(strength) ||
    !CHANGE_MODES.some((m) => m.id === mode)
  )
    throw new Error('Invalid crop or change setting');
  if (cells.some((c) => !Number.isInteger(c) || c < 0 || c >= GRID * GRID))
    throw new Error('Invalid region index');
  const out = new Uint8ClampedArray(source);
  if (mode === 'mask' || mode === 'darken') {
    const selected = new Set(cells);
    for (let y = 0; y < size; y++)
      for (let x = 0; x < size; x++) {
        const i = (y * size + x) * 4;
        if (mode === 'mask' && !selected.has(Math.floor(y / 32) * GRID + Math.floor(x / 32)))
          continue;
        for (let c = 0; c < 3; c++)
          out[i + c] =
            mode === 'mask'
              ? source[i + c] * (1 - strength / 3) + (127 * strength) / 3
              : source[i + c] * [0.8, 0.6, 0.4][strength - 1];
      }
    return out;
  }
  // Summed area table gives exact clipped-window/block means in constant time per channel.
  const pitch = size + 1;
  const integral = new Float64Array(pitch * pitch * 3);
  for (let y = 1; y <= size; y++)
    for (let x = 1; x <= size; x++)
      for (let c = 0; c < 3; c++) {
        const i = (y * pitch + x) * 3 + c;
        integral[i] =
          source[((y - 1) * size + x - 1) * 4 + c] +
          integral[i - 3] +
          integral[i - pitch * 3] -
          integral[i - (pitch + 1) * 3];
      }
  const radius = [1, 3, 5][strength - 1],
    block = [4, 8, 16][strength - 1];
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const x0 = mode === 'blur' ? Math.max(0, x - radius) : Math.floor(x / block) * block;
      const y0 = mode === 'blur' ? Math.max(0, y - radius) : Math.floor(y / block) * block;
      const x1 = mode === 'blur' ? Math.min(size, x + radius + 1) : Math.min(size, x0 + block);
      const y1 = mode === 'blur' ? Math.min(size, y + radius + 1) : Math.min(size, y0 + block);
      for (let c = 0; c < 3; c++) {
        const sum =
          integral[(y1 * pitch + x1) * 3 + c] -
          integral[(y0 * pitch + x1) * 3 + c] -
          integral[(y1 * pitch + x0) * 3 + c] +
          integral[(y0 * pitch + x0) * 3 + c];
        out[(y * size + x) * 4 + c] = sum / ((x1 - x0) * (y1 - y0));
      }
    }
  return out;
}
export function uncertainty(probabilities: readonly number[]) {
  if (
    probabilities.length !== 10 ||
    probabilities.some((p) => !Number.isFinite(p) || p < 0 || p > 1) ||
    Math.abs(probabilities.reduce((a, b) => a + b, 0) - 1) > 1e-4
  )
    throw new Error('Invalid probabilities');
  const sorted = [...probabilities].sort((a, b) => b - a);
  return {
    topScore: sorted[0],
    margin: sorted[0] - sorted[1],
    entropy: Math.max(
      0,
      Math.min(
        1,
        -probabilities.reduce((a, p) => a + (p > 0 ? p * Math.log(p) : 0), 0) /
          Math.log(probabilities.length),
      ),
    ),
  };
}
