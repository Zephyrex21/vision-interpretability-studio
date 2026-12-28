import { useCallback, useEffect, useRef } from 'react';

/** Abort superseded work and invalidate completions after unmount. */
export function useLatestRequest() {
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  return useCallback(() => {
    active.current?.abort();
    active.current = new AbortController();
    return active.current.signal;
  }, []);
}
