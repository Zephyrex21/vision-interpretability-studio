import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { WorkbenchProvider } from './WorkbenchContext';
import { useWorkbench } from './useWorkbench';
import { SAMPLE_IMAGES } from '../data/sampleImages';
import { experimentReport, reportMarkdown } from './experiment-report';

const run = { tool: 'Grad-CAM', model: 'ResNet-18', target: 3, results: { score: 0.75 } };
describe('shared workbench session', () => {
  it('shares the chosen image and target across tabs, but resets target on image changes', () => {
    const { result } = renderHook(useWorkbench, { wrapper: WorkbenchProvider });
    act(() => result.current.selectSample(SAMPLE_IMAGES[1].filename));
    act(() => result.current.setTarget(4));
    act(() => result.current.setActiveTab('model-lab'));
    expect(result.current.image.sampleFilename).toBe(SAMPLE_IMAGES[1].filename);
    expect(result.current.target).toBe(4);
    act(() => result.current.selectSample(SAMPLE_IMAGES[2].filename));
    expect(result.current.target).toBeNull();
  });
  it('rejects stale completions and limits history to 50', () => {
    const { result } = renderHook(useWorkbench, { wrapper: WorkbenchProvider });
    const old = result.current.image.id;
    act(() => result.current.selectSample(SAMPLE_IMAGES[1].filename));
    act(() => result.current.recordExperiment(old, run));
    expect(result.current.history).toHaveLength(0);
    act(() => {
      for (let i = 0; i < 55; i++) result.current.recordExperiment(result.current.image.id, run);
    });
    expect(result.current.history).toHaveLength(50);
    expect(result.current.history[0].id).toBe(6);
    act(() => result.current.clearHistory());
    expect(result.current.history).toEqual([]);
  });
  it('keeps uploaded image URLs alive until changed, excluding them from reports', () => {
    const create = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:private');
    const revoke = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      const { result } = renderHook(useWorkbench, { wrapper: WorkbenchProvider });
      act(() =>
        result.current.selectFile(new File(['pixels'], 'local.png', { type: 'image/png' })),
      );
      act(() => result.current.setActiveTab('layers'));
      expect(result.current.image.url).toBe('blob:private');
      expect(revoke).not.toHaveBeenCalled();
      act(() => result.current.recordExperiment(result.current.image.id, run));
      const report = experimentReport(result.current.history);
      expect(JSON.stringify(report)).not.toContain('blob:private');
      expect(reportMarkdown(report)).toContain('local.png');
      act(() => result.current.selectSample(SAMPLE_IMAGES[0].filename));
      expect(revoke).toHaveBeenCalledWith('blob:private');
    } finally {
      create.mockRestore();
      revoke.mockRestore();
    }
  });
});
