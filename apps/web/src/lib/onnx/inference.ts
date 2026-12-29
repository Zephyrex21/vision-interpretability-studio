import { getSession, ort } from './session';
import {
  drawModelInputCanvas,
  imageToTensor,
  modelCanvasToTensor,
  MODEL_IMG_SIZE,
} from './preprocess';
import { planRegions, regionRects } from '../explanation/evidence';
import type { RegionEvidence } from '../explanation/evidence';
import classLabelsData from '../../data/classLabels.json';
import fcWeightsData from '../../data/fcWeights.json';
import stageMetadata from '../../data/stageMetadata.json';

export const CLASS_LABELS: string[] = classLabelsData;

interface FcWeights {
  weight: number[][]; // [numClasses, numChannels]
  bias: number[];
  shape: [number, number];
}
const FC_WEIGHTS = fcWeightsData as FcWeights;

interface StageInfo {
  name: string;
  label: string;
  shape: (string | number)[];
}
const STAGES = stageMetadata as StageInfo[];

const LOGITS_OUTPUT = 'logits';
const ACTIVATION_OUTPUT = '/backbone/layer4/layer4.1/relu_1/Relu_output_0';

export interface ClassificationResult {
  predictedIndex: number;
  predictedLabel: string;
  confidence: number;
  probabilities: number[]; // aligned with CLASS_LABELS
}

export interface GradCamResult {
  /** Row-major [H, W] values in [0, 1], H and W are the raw activation map size (5x5 for this model). */
  cam: Float32Array;
  height: number;
  width: number;
}

function softmax(logits: Float32Array | number[]): number[] {
  const arr = Array.from(logits);
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/**
 * Computes Grad-CAM as a pure forward-only operation.
 *
 * This model's architecture ends in Global-Average-Pool -> single Linear
 * layer. For that specific architecture, Grad-CAM's channel weighting
 * (normally "global-average-pool the gradient of the class score w.r.t.
 * each activation channel") is proportional to that Linear
 * layer's own weight row (by 1 / spatial size) for the target class — this is the classic CAM
 * result (Zhou et al. 2016), and the Grad-CAM paper (Selvaraju et al.
 * 2017, Sec. 3) proves Grad-CAM reduces exactly to CAM for this
 * architecture. So we get an exact result with zero backpropagation,
 * which matters because ONNX Runtime Web's inference API doesn't support
 * autograd.
 */
function computeCAM(
  activationData: Float32Array,
  dims: readonly number[],
  classIdx: number,
): GradCamResult {
  const [, channels, height, width] = dims;
  const spatial = height * width;
  const weightRow = FC_WEIGHTS.weight[classIdx];

  const cam = new Float32Array(spatial);
  for (let c = 0; c < channels; c++) {
    const w = weightRow[c];
    const offset = c * spatial;
    for (let i = 0; i < spatial; i++) {
      cam[i] += w * activationData[offset + i];
    }
  }

  // ReLU
  for (let i = 0; i < spatial; i++) cam[i] = Math.max(cam[i], 0);

  // Min-max normalize to [0, 1]
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < spatial; i++) {
    if (cam[i] < min) min = cam[i];
    if (cam[i] > max) max = cam[i];
  }
  const range = max - min || 1e-8;
  for (let i = 0; i < spatial; i++) cam[i] = (cam[i] - min) / range;

  return { cam, height, width };
}

export interface InferenceResult {
  classification: ClassificationResult;
  gradcam: GradCamResult;
  targetClassIndex: number;
}

function classifyFromLogits(logits: Float32Array): ClassificationResult {
  const probabilities = softmax(logits);
  const predictedIndex = probabilities.indexOf(Math.max(...probabilities));
  return {
    predictedIndex,
    predictedLabel: CLASS_LABELS[predictedIndex],
    confidence: probabilities[predictedIndex],
    probabilities,
  };
}

/** Resolve an explanation target independently of the actual top-1 prediction. */
function resolveTarget(classification: ClassificationResult, targetClassIdx?: number) {
  const target = targetClassIdx ?? classification.predictedIndex;
  if (!Number.isInteger(target) || target < 0 || target >= CLASS_LABELS.length) {
    throw new Error('Invalid explanation target');
  }
  return target;
}

/** Fetch only the outputs needed and release tensors on every path. */
async function runModel<T>(
  session: ort.InferenceSession,
  tensor: ort.Tensor,
  names: string[],
  consume: (outputs: ort.InferenceSession.ReturnType) => T,
): Promise<T> {
  let outputs: ort.InferenceSession.ReturnType | undefined;
  try {
    outputs = await session.run({ [session.inputNames[0]]: tensor }, names);
    return consume(outputs);
  } finally {
    tensor.dispose();
    if (outputs) Object.values(outputs).forEach((value) => value.dispose());
  }
}

/**
 * Runs the full pipeline: preprocess -> single forward pass -> softmax
 * classification + exact Grad-CAM, for the predicted class.
 */
export async function classifyWithGradCam(
  source: HTMLImageElement | HTMLCanvasElement,
  targetClassIdx?: number,
): Promise<InferenceResult> {
  return classifyModelCropWithGradCam(drawModelInputCanvas(source), targetClassIdx);
}

/** The crop has already been prepared; never crop an exact model input twice. */
export async function classifyModelCropWithGradCam(
  crop: HTMLCanvasElement,
  targetClassIdx?: number,
): Promise<InferenceResult> {
  const session = await getSession();
  const tensor = modelCanvasToTensor(crop);
  return runModel(session, tensor, [LOGITS_OUTPUT, ACTIVATION_OUTPUT], (outputs) => {
    const classification = classifyFromLogits(outputs[LOGITS_OUTPUT].data as Float32Array);
    const targetClassIndex = resolveTarget(classification, targetClassIdx);
    const activationTensor = outputs[ACTIVATION_OUTPUT];
    const gradcam = computeCAM(
      activationTensor.data as Float32Array,
      activationTensor.dims,
      targetClassIndex,
    );
    return { classification, gradcam, targetClassIndex };
  });
}

/** Classification only, on already prepared pixels (no resize/crop or attribution). */
export async function classifyPreparedCrop(
  crop: HTMLCanvasElement,
  signal?: AbortSignal,
): Promise<ClassificationResult> {
  if (crop.width !== MODEL_IMG_SIZE || crop.height !== MODEL_IMG_SIZE)
    throw new Error('Expected exact model crop');
  signal?.throwIfAborted();
  const session = await getSession();
  signal?.throwIfAborted();
  const result = await runModel(session, modelCanvasToTensor(crop), [LOGITS_OUTPUT], (outputs) =>
    classifyFromLogits(outputs[LOGITS_OUTPUT].data as Float32Array),
  );
  signal?.throwIfAborted();
  if (!result.probabilities.every(Number.isFinite)) throw new Error('Invalid prediction');
  return result;
}

/** Two equal-area perturbations on the exact same model input and target. */
export async function testAttributionRegions(
  crop: HTMLCanvasElement,
  baseline: InferenceResult,
  signal?: AbortSignal,
): Promise<RegionEvidence | null> {
  const plan = planRegions(baseline.gradcam);
  if (!plan) return null;
  if (crop.width !== MODEL_IMG_SIZE || crop.height !== MODEL_IMG_SIZE)
    throw new Error('Expected exact model crop');
  signal?.throwIfAborted();
  const session = await getSession();
  const target = baseline.targetClassIndex;
  async function test(cells: number[]) {
    signal?.throwIfAborted();
    const masked = document.createElement('canvas');
    masked.width = crop.width;
    masked.height = crop.height;
    const ctx = masked.getContext('2d');
    if (!ctx) throw new Error('Canvas unavailable');
    ctx.drawImage(crop, 0, 0);
    ctx.fillStyle = 'rgb(127, 127, 127)';
    for (const { x, y, w, h } of regionRects(plan!, cells, crop.width)) ctx.fillRect(x, y, w, h);
    const classification = await runModel(
      session,
      modelCanvasToTensor(masked),
      [LOGITS_OUTPUT],
      (outputs) => classifyFromLogits(outputs[LOGITS_OUTPUT].data as Float32Array),
    );
    signal?.throwIfAborted();
    if (!classification.probabilities.every(Number.isFinite))
      throw new Error('Non-finite masked prediction');
    return {
      score: classification.probabilities[target],
      prediction: classification.predictedLabel,
      imageUrl: masked.toDataURL(),
    };
  }
  const high = await test(plan.high);
  const low = await test(plan.low);
  return {
    plan,
    target: CLASS_LABELS[target],
    original: {
      score: baseline.classification.probabilities[target],
      prediction: baseline.classification.predictedLabel,
      imageUrl: crop.toDataURL(),
    },
    high,
    low,
  };
}

export interface StageActivationMap {
  label: string;
  /** Row-major [H, W] values in [0, 1] — mean absolute activation per spatial location, normalized. */
  energy: Float32Array;
  height: number;
  width: number;
}

export interface LayerScrubResult {
  classification: ClassificationResult;
  stages: StageActivationMap[];
}

/**
 * Computes a per-stage "energy map": mean absolute activation across all
 * channels at each spatial location, normalized to [0, 1]. Unlike Grad-CAM,
 * this isn't class-discriminative (it doesn't answer "why this class") —
 * it answers "where is this layer's activity concentrated," which is the
 * right question for a layer-scrubber showing how depth changes what a
 * network responds to. Pure forward-pass math, same as Grad-CAM's approach:
 * no backpropagation involved.
 */
function computeEnergyMap(
  activationData: Float32Array,
  dims: readonly number[],
): { energy: Float32Array; height: number; width: number } {
  const [, channels, height, width] = dims;
  const spatial = height * width;
  const energy = new Float32Array(spatial);

  for (let c = 0; c < channels; c++) {
    const offset = c * spatial;
    for (let i = 0; i < spatial; i++) {
      energy[i] += Math.abs(activationData[offset + i]);
    }
  }
  for (let i = 0; i < spatial; i++) energy[i] /= channels;

  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < spatial; i++) {
    if (energy[i] < min) min = energy[i];
    if (energy[i] > max) max = energy[i];
  }
  const range = max - min || 1e-8;
  for (let i = 0; i < spatial; i++) energy[i] = (energy[i] - min) / range;

  return { energy, height, width };
}

/**
 * Runs the full pipeline for the layer-scrubber: one forward pass ->
 * classification (for context) + an energy map at every network depth
 * exposed by the export script (stem, layer1-4).
 */
export async function classifyWithLayerActivations(
  source: HTMLImageElement | HTMLCanvasElement,
): Promise<LayerScrubResult> {
  const session = await getSession();
  const tensor = await imageToTensor(source);

  return runModel(
    session,
    tensor,
    [LOGITS_OUTPUT, ...STAGES.map((stage) => stage.name)],
    (outputs) => {
      const classification = classifyFromLogits(outputs[LOGITS_OUTPUT].data as Float32Array);
      const stages = STAGES.map((stage) => {
        const tensorOut = outputs[stage.name];
        const { energy, height, width } = computeEnergyMap(
          tensorOut.data as Float32Array,
          tensorOut.dims,
        );
        return { label: stage.label, energy, height, width };
      });
      return { classification, stages };
    },
  );
}

export interface OcclusionResult {
  classification: ClassificationResult;
  /** Row-major [gridSize, gridSize] values in [0, 1] — how much occluding
   *  that patch dropped the original predicted class's confidence,
   *  normalized so the most damaging patch is 1. Deliberately the same
   *  shape convention as GradCamResult so the existing heatmap renderer
   *  (renderGradCamOverlay) works on it completely unmodified. */
  sensitivity: Float32Array;
  gridSize: number;
}

export const OCCLUSION_GRID_SIZE = 8;
const OCCLUSION_FILL = 'rgb(127, 127, 127)';

/** Pure math: given a baseline confidence and each patch's occluded
 *  confidence (row-major), returns the normalized-to-[0,1] drop map.
 *  Split out from the async orchestration below so it's unit-testable
 *  without a real ONNX session — same pattern as computeCAM/computeEnergyMap. */
function computeOcclusionMap(baseConfidence: number, occludedConfidences: number[]): Float32Array {
  const drops = new Float32Array(occludedConfidences.length);
  let max = 0;
  for (let i = 0; i < occludedConfidences.length; i++) {
    const drop = Math.max(baseConfidence - occludedConfidences[i], 0);
    drops[i] = drop;
    if (drop > max) max = drop;
  }
  if (max > 0) {
    for (let i = 0; i < drops.length; i++) drops[i] /= max;
  }
  return drops;
}

/**
 * Occlusion sensitivity (Zeiler & Fergus, 2014): slide an opaque gray
 * patch across the image, one grid cell at a time, and measure how much
 * each occlusion hurts the model's confidence in its own original answer.
 * A patch that mattered a lot for the decision causes a big confidence
 * drop when covered; an irrelevant patch causes almost none.
 *
 * Unlike Grad-CAM, this needs no access to intermediate activations or
 * weights at all — it's entirely black-box, inference-only, and would
 * work identically even against a model with no exported internals. The
 * tradeoff is cost: instead of one forward pass, it's gridSize x gridSize
 * of them (64 for the default 8x8 grid) — which is exactly why this
 * technique, unlike Grad-CAM, genuinely needs the progress callback.
 */
export async function computeOcclusionSensitivity(
  source: HTMLImageElement | HTMLCanvasElement,
  onProgress?: (done: number, total: number) => void,
  gridSize: number = OCCLUSION_GRID_SIZE,
  signal?: AbortSignal,
): Promise<OcclusionResult> {
  if (!Number.isInteger(gridSize) || gridSize < 1 || gridSize > MODEL_IMG_SIZE) {
    throw new Error('Invalid occlusion grid size');
  }
  signal?.throwIfAborted();
  const session = await getSession();
  signal?.throwIfAborted();

  // Establish the model's own view of the image once (center-cropped,
  // resized to MODEL_IMG_SIZE) — every occlusion patch is placed in this
  // exact pixel space, and the baseline classification comes from it too.
  const baseCanvas = drawModelInputCanvas(source, MODEL_IMG_SIZE);
  const classification = await runModel(
    session,
    modelCanvasToTensor(baseCanvas),
    [LOGITS_OUTPUT],
    (outputs) => classifyFromLogits(outputs[LOGITS_OUTPUT].data as Float32Array),
  );
  const targetIdx = classification.predictedIndex;

  const patchSize = MODEL_IMG_SIZE / gridSize;
  const total = gridSize * gridSize;
  const occludedConfidences: number[] = new Array(total);

  const occludedCanvas = document.createElement('canvas');
  occludedCanvas.width = MODEL_IMG_SIZE;
  occludedCanvas.height = MODEL_IMG_SIZE;
  const ctx = occludedCanvas.getContext('2d');
  if (!ctx) throw new Error('Could not acquire 2D canvas context');

  for (let row = 0; row < gridSize; row++) {
    for (let col = 0; col < gridSize; col++) {
      signal?.throwIfAborted();
      // Redraw the pristine base image fully each time, then cover just
      // this one cell — never cumulative across iterations.
      ctx.drawImage(baseCanvas, 0, 0);
      ctx.fillStyle = OCCLUSION_FILL;
      ctx.fillRect(col * patchSize, row * patchSize, patchSize, patchSize);

      const probs = await runModel(
        session,
        modelCanvasToTensor(occludedCanvas),
        [LOGITS_OUTPUT],
        (outputs) => softmax(outputs[LOGITS_OUTPUT].data as Float32Array),
      );
      signal?.throwIfAborted();

      const idx = row * gridSize + col;
      occludedConfidences[idx] = probs[targetIdx];

      onProgress?.(idx + 1, total);
      // Yield to the event loop so the progress UI actually repaints
      // between passes instead of the whole loop reading as one long
      // blocking task to the browser.
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  const sensitivity = computeOcclusionMap(classification.confidence, occludedConfidences);
  return { classification, sensitivity, gridSize };
}

// Exported for unit testing the math in isolation, without a real session.
export const __internal = {
  computeCAM,
  computeEnergyMap,
  computeOcclusionMap,
  softmax,
  classifyFromLogits,
  resolveTarget,
  runModel,
};

/** Actual global-average pooled last-convolution activations, not probabilities. */
export async function extractEmbedding(
  source: HTMLImageElement | HTMLCanvasElement,
  signal?: AbortSignal,
) {
  signal?.throwIfAborted();
  const session = await getSession();
  signal?.throwIfAborted();
  const result = await runModel(
    session,
    modelCanvasToTensor(drawModelInputCanvas(source)),
    [LOGITS_OUTPUT, ACTIVATION_OUTPUT],
    (outputs) => {
      const t = outputs[ACTIVATION_OUTPUT];
      const [, channels, height, width] = t.dims;
      const data = t.data as Float32Array;
      const spatial = height * width;
      const vector = Array.from({ length: channels }, (_, c) => {
        let sum = 0;
        for (let i = 0; i < spatial; i++) sum += data[c * spatial + i];
        return sum / spatial;
      });
      return {
        vector,
        classification: classifyFromLogits(outputs[LOGITS_OUTPUT].data as Float32Array),
      };
    },
  );
  signal?.throwIfAborted();
  if (!result.vector.every(Number.isFinite)) throw new Error('Invalid embedding');
  return result;
}
