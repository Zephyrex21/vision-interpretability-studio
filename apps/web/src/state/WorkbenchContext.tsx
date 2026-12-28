import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { SAMPLE_IMAGES, sampleImageUrl } from '../data/sampleImages';
import { WorkbenchContext, normalizeTab } from './workbench-context';
import type {
  Experiment,
  ExperimentInput,
  SharedImage,
  VisualizationTab,
  WorkbenchState,
} from './workbench-context';

export type { VisualizationTab, WorkbenchState } from './workbench-context';
export function WorkbenchProvider({
  children,
  initialTab,
  controlledTab,
  onTabChange,
}: {
  children: ReactNode;
  initialTab?: string | null;
  controlledTab?: VisualizationTab;
  onTabChange?: (tab: VisualizationTab) => void;
}) {
  const [localTab, setLocalTab] = useState<VisualizationTab>(() => normalizeTab(initialTab));
  const activeTab = controlledTab ?? localTab;
  const setActiveTab = onTabChange ?? setLocalTab;
  const [image, setImage] = useState<SharedImage>(() => ({
    id: 0,
    url: sampleImageUrl(SAMPLE_IMAGES[0].filename),
    name: SAMPLE_IMAGES[0].label,
    sampleFilename: SAMPLE_IMAGES[0].filename,
  }));
  const current = useRef(image);
  const sequence = useRef(0);
  const [target, setTarget] = useState<number | null>(null);
  const [history, setHistory] = useState<Experiment[]>([]);
  useEffect(
    () => () => {
      if (image.url.startsWith('blob:')) URL.revokeObjectURL(image.url);
    },
    [image],
  );
  const selectSample = useCallback((filename: string) => {
    const sample = SAMPLE_IMAGES.find((s) => s.filename === filename);
    if (!sample || current.current.sampleFilename === filename) return;
    const next = {
      id: current.current.id + 1,
      name: sample.label,
      url: sampleImageUrl(filename),
      sampleFilename: filename,
    };
    current.current = next;
    setTarget(null);
    setImage(next);
  }, []);
  const selectFile = useCallback(
    (file: File) => {
      const next = {
        id: current.current.id + 1,
        name: file.name,
        url: URL.createObjectURL(file),
        sampleFilename: null,
        origin: activeTab,
      };
      current.current = next;
      setTarget(null);
      setImage(next);
    },
    [activeTab],
  );
  const recordExperiment = useCallback((imageId: number, entry: ExperimentInput) => {
    const source = current.current;
    if (imageId !== source.id) return;
    const experiment: Experiment = {
      ...entry,
      id: ++sequence.current,
      timestamp: new Date().toISOString(),
      image: { id: source.id, name: source.name, sampleFilename: source.sampleFilename },
    };
    setHistory((previous) => [...previous, experiment].slice(-50));
  }, []);
  const clearHistory = useCallback(() => setHistory([]), []);
  const value = useMemo<WorkbenchState>(
    () => ({
      activeTab,
      setActiveTab,
      image,
      selectSample,
      selectFile,
      target,
      setTarget,
      history,
      recordExperiment,
      clearHistory,
    }),
    [
      activeTab,
      setActiveTab,
      image,
      selectSample,
      selectFile,
      target,
      history,
      recordExperiment,
      clearHistory,
    ],
  );
  return <WorkbenchContext.Provider value={value}>{children}</WorkbenchContext.Provider>;
}
