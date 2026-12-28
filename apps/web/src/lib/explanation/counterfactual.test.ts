import { describe, expect, it } from 'vitest';
import { CROP_SIZE, LEVELS, modifyPixels, uncertainty } from './counterfactual';
const pixel = (x: number, y: number) => (y * CROP_SIZE + x) * 4;
function image() {
  const data = new Uint8ClampedArray(CROP_SIZE * CROP_SIZE * 4);
  for (let i = 0; i < data.length; i += 4) data.set([200, 100, 50, 255], i);
  return data;
}
describe('counterfactual pixel protocol', () => {
  it('changes exactly the selected 32x32 grid cell, preserving all other pixels and source', () => {
    const source = image(),
      changed = modifyPixels(source, 'mask', 3, [6, 6]);
    let count = 0;
    for (let i = 0; i < source.length; i += 4) {
      if (changed[i] !== source[i]) count++;
      expect(changed[i + 3]).toBe(source[i + 3]);
    }
    expect(count).toBe(32 * 32);
    expect(Array.from(changed.slice(pixel(32, 32), pixel(32, 32) + 4))).toEqual([
      127, 127, 127, 255,
    ]);
    expect(Array.from(source.slice(pixel(32, 32), pixel(32, 32) + 4))).toEqual([200, 100, 50, 255]);
    expect(changed[pixel(64, 32)]).toBe(200);
  });
  it('applies independent levels and identity for empty selection', () => {
    const source = image();
    expect(modifyPixels(source, 'mask', 3, [])).toEqual(source);
    expect(LEVELS.map((level) => modifyPixels(source, 'darken', level)[0])).toEqual([160, 120, 80]);
    expect(modifyPixels(source, 'mask', 1, [0])[0]).toBe(176);
    expect(() => modifyPixels(source, 'mask', 3, [25])).toThrow();
  });
  it('keeps constant images unchanged under blur/pixelation and averages a known impulse', () => {
    const source = image();
    expect(modifyPixels(source, 'blur', 3)).toEqual(source);
    expect(modifyPixels(source, 'pixelate', 3)).toEqual(source);
    const impulse = new Uint8ClampedArray(source.length);
    impulse[pixel(0, 0)] = 255;
    expect(modifyPixels(impulse, 'blur', 1)[pixel(0, 0)]).toBe(64);
    expect(modifyPixels(impulse, 'pixelate', 1)[pixel(0, 0)]).toBe(16);
    expect(modifyPixels(impulse, 'pixelate', 1)[pixel(4, 0)]).toBe(0);
  });
  it('reports finite normalized entropy and margins, rejecting invalid scores', () => {
    expect(uncertainty([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])).toEqual({
      topScore: 1,
      margin: 1,
      entropy: 0,
    });
    expect(uncertainty(Array(10).fill(0.1)).entropy).toBeCloseTo(1);
    expect(uncertainty([0.6, 0.4, 0, 0, 0, 0, 0, 0, 0, 0]).margin).toBeCloseTo(0.2);
    expect(() => uncertainty(Array(10).fill(0.2))).toThrow();
  });
});
