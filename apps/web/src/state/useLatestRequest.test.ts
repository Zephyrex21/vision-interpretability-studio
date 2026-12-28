import { renderHook } from '@testing-library/react';
import { expect, it } from 'vitest';
import { useLatestRequest } from './useLatestRequest';

it('invalidates previous work and pending work on unmount', () => {
  const { result, unmount } = renderHook(() => useLatestRequest());
  const first = result.current();
  const second = result.current();
  expect(first.aborted).toBe(true);
  expect(second.aborted).toBe(false);
  unmount();
  expect(second.aborted).toBe(true);
});
