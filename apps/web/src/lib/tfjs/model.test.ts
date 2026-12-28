import * as tf from '@tensorflow/tfjs';
import { expect, it, vi } from 'vitest';
import { getWeights, isTfjsReady } from './model';

it('clears failed or incomplete weight downloads and retries successfully', async () => {
  await tf.setBackend('cpu');
  const names = [
    'input_mean',
    'input_std',
    'fc_kernel',
    'fc_bias',
    ...Array.from({ length: 20 }, (_, i) => [`conv${i}_kernel`, `conv${i}_bias`]).flat(),
  ];
  const manifest = names.map((name, index) => ({
    name,
    shape: [1],
    byteOffset: index * 4,
    byteLength: 4,
  }));
  const binary = new Float32Array(names.length).buffer;
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce({ ok: false })
    .mockResolvedValueOnce({ ok: true })
    .mockResolvedValueOnce({ ok: true, json: async () => [] })
    .mockResolvedValueOnce({ ok: true })
    .mockResolvedValueOnce({ ok: true, json: async () => manifest })
    .mockResolvedValueOnce({ ok: true, arrayBuffer: async () => binary });
  vi.stubGlobal('fetch', fetchMock);
  try {
    await expect(getWeights()).rejects.toThrow('Could not download');
    expect(isTfjsReady()).toBe(false);
    await expect(getWeights()).rejects.toThrow('Incomplete');
    const weights = await getWeights();
    expect(Object.keys(weights)).toHaveLength(names.length);
    expect(isTfjsReady()).toBe(true);
    tf.dispose(Object.values(weights));
  } finally {
    vi.unstubAllGlobals();
  }
});
