import { describe, expect, it, vi } from 'vitest';
import { getSession, isSessionReady, ort } from './session';

describe('ONNX session retry', () => {
  it('shares pending loads, clears a failed load and retries', async () => {
    const fakeSession = {} as ort.InferenceSession;
    const create = vi
      .spyOn(ort.InferenceSession, 'create')
      .mockRejectedValueOnce(new Error('temporary network failure'))
      .mockResolvedValueOnce(fakeSession);
    try {
      const first = getSession();
      expect(getSession()).toBe(first);
      await expect(first).rejects.toThrow('temporary network failure');
      expect(isSessionReady()).toBe(false);
      await expect(getSession()).resolves.toBe(fakeSession);
      expect(getSession()).toBe(getSession());
      expect(isSessionReady()).toBe(true);
      expect(create).toHaveBeenCalledTimes(2);
    } finally {
      create.mockRestore();
    }
  });
});
