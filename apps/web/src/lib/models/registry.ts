import labels from '../../data/classLabels.json';
import type { GradCamResult } from '../onnx/inference';

export type ExplanationMethod = 'gradcam' | 'ig';
export type ModelId = 'resnet18' | 'pooled-mlp' | 'compact-cnn';
export interface ModelPrediction {
  probabilities: number[];
  predictedIndex: number;
}
export interface ModelAdapter {
  id: ModelId;
  name: string;
  description: string;
  methods: readonly ExplanationMethod[];
  predict: (source: HTMLImageElement) => Promise<ModelPrediction>;
}
function prediction(probabilities: number[]): ModelPrediction {
  return { probabilities, predictedIndex: probabilities.indexOf(Math.max(...probabilities)) };
}
export const MODEL_LABELS = labels;
export const MODELS: Record<ModelId, ModelAdapter> = {
  resnet18: {
    id: 'resnet18',
    name: 'ResNet-18',
    description: 'Convolutional vision model · ONNX / TF.js',
    methods: ['gradcam', 'ig'],
    predict: async (source) => {
      const { classifyWithGradCam } = await import('../onnx/inference');
      return prediction((await classifyWithGradCam(source)).classification.probabilities);
    },
  },
  'compact-cnn': {
    id: 'compact-cnn',
    name: 'Compact CNN',
    description: 'Three convolutional layers · local JavaScript',
    methods: ['gradcam'],
    predict: async (source) => {
      const { classifyCompact } = await import('./compactCnn');
      return prediction((await classifyCompact(source)).probabilities);
    },
  },
  'pooled-mlp': {
    id: 'pooled-mlp',
    name: 'Pooled MLP',
    description: 'Compact RGB / edge-feature baseline · JavaScript',
    methods: [],
    predict: async (source) => {
      const { classifyPooled } = await import('./pooledMlp');
      return prediction(await classifyPooled(source));
    },
  },
};
export function supportsMethod(id: ModelId, method: ExplanationMethod) {
  return MODELS[id].methods.includes(method);
}
export async function explainModel(
  id: ModelId,
  method: ExplanationMethod,
  source: HTMLImageElement,
  target: number,
  steps: number,
  signal?: AbortSignal,
  progress?: (done: number, total: number) => void,
): Promise<{
  map: GradCamResult;
  completeness?: {
    scoreDifference: number;
    attributionSum: number;
    residual: number;
    steps: number;
  };
}> {
  if (!supportsMethod(id, method)) throw new Error('Explanation is unavailable for this model');
  if (!Number.isInteger(target) || target < 0 || target >= labels.length)
    throw new Error('Invalid target');
  signal?.throwIfAborted();
  if (id === 'compact-cnn' && method === 'gradcam') {
    const { classifyCompact } = await import('./compactCnn');
    return { map: (await classifyCompact(source, target)).map! };
  }
  if (method === 'gradcam') {
    const { classifyWithGradCam } = await import('../onnx/inference');
    return { map: (await classifyWithGradCam(source, target)).gradcam };
  }
  const { explainIntegratedGradients } = await import('../tfjs/integratedGradients');
  const {
    map,
    scoreDifference,
    attributionSum,
    residual,
    steps: completedSteps,
  } = await explainIntegratedGradients(source, target, steps, signal, progress);
  return {
    map,
    completeness: { scoreDifference, attributionSum, residual, steps: completedSteps },
  };
}
