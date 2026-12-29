import { createContext } from 'react';

export type VisualizationTab =
  | 'gradcam'
  | 'layers'
  | 'features'
  | 'adversarial'
  | 'compare'
  | 'occlusion'
  | 'model-lab'
  | 'what-if'
  | 'research'
  | 'intelligence';

const VALID_TABS: VisualizationTab[] = [
  'gradcam',
  'layers',
  'features',
  'adversarial',
  'compare',
  'occlusion',
  'model-lab',
  'what-if',
  'research',
  'intelligence',
];

export function normalizeTab(tab?: string | null): VisualizationTab {
  return VALID_TABS.includes(tab as VisualizationTab) ? (tab as VisualizationTab) : 'gradcam';
}

export interface SharedImage {
  id: number;
  url: string;
  name: string;
  sampleFilename: string | null;
  origin?: VisualizationTab;
}
export interface ExperimentInput {
  tool: string;
  model: string;
  target: number | null;
  results: Record<string, unknown>;
}
export interface Experiment extends ExperimentInput {
  id: number;
  timestamp: string;
  image: Omit<SharedImage, 'url' | 'origin'>;
}
export interface WorkbenchState {
  activeTab: VisualizationTab;
  setActiveTab: (tab: VisualizationTab) => void;
  image: SharedImage;
  selectSample: (filename: string) => void;
  selectFile: (file: File) => void;
  target: number | null;
  setTarget: (target: number | null) => void;
  history: Experiment[];
  recordExperiment: (imageId: number, entry: ExperimentInput) => void;
  clearHistory: () => void;
}

export const WorkbenchContext = createContext<WorkbenchState | undefined>(undefined);
