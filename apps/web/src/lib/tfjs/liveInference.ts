import * as tf from '@tensorflow/tfjs';
import { getWeights, fullForward } from './model';
import { fgsmDirection, applyFgsmDirection } from './fgsm';
import { gradCamPlusPlus } from './gradcamPlusPlus';
import type { GradCamPlusPlusResult } from './gradcamPlusPlus';
import { imageToTensorNHWC } from './preprocess';
import classLabelsData from '../../data/classLabels.json';

export const CLASS_LABELS: string[] = classLabelsData;

function softmax(logits: Float32Array): number[] {
  const arr = Array.from(logits);
  const max = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export interface TfjsClassification {
  predictedIndex: number;
  predictedLabel: string;
  confidence: number;
}

async function classifyTensor(
  pixelValues: tf.Tensor4D,
  w: Awaited<ReturnType<typeof getWeights>>,
): Promise<TfjsClassification> {
  const logits = fullForward(pixelValues, w);
  let logitsData: Float32Array;
  try {
    logitsData = (await logits.data()) as Float32Array;
  } finally {
    logits.dispose();
  }

  const probabilities = softmax(logitsData);
  const predictedIndex = probabilities.indexOf(Math.max(...probabilities));
  return {
    predictedIndex,
    predictedLabel: CLASS_LABELS[predictedIndex],
    confidence: probabilities[predictedIndex],
  };
}

export interface LiveAdversarialResult {
  clean: TfjsClassification;
  adversarial: TfjsClassification;
  cleanCanvas: HTMLCanvasElement;
  adversarialCanvas: HTMLCanvasElement;
  epsilon: number;
}

/** Renders a [1,H,W,3] float tensor in [0,1] onto a fresh canvas. */
async function tensorToCanvas(pixelValues: tf.Tensor4D): Promise<HTMLCanvasElement> {
  const canvas = document.createElement('canvas');
  const [, height, width] = pixelValues.shape;
  canvas.width = width;
  canvas.height = height;
  const squeezed = tf.tidy(() => pixelValues.squeeze([0]) as tf.Tensor3D);
  try {
    await tf.browser.toPixels(squeezed, canvas);
    return canvas;
  } finally {
    squeezed.dispose();
  }
}

/**
 * Cache only CPU arrays and classification for a decoded image; weights remain
 * shared by the existing loader. Weak keys let discarded uploads be collected.
 * Every epsilon is applied to the original image, not the previous attack.
 */
interface PreparedFgsm {
  clean: TfjsClassification;
  pixels: Float32Array;
  direction: Float32Array;
  shape: [number, number, number, number];
}
const preparedImages = new WeakMap<HTMLImageElement, Promise<PreparedFgsm>>();

function prepareFgsm(source: HTMLImageElement): Promise<PreparedFgsm> {
  let pending = preparedImages.get(source);
  if (!pending) {
    pending = (async () => {
      const w = await getWeights();
      const pixels = imageToTensorNHWC(source);
      let direction: tf.Tensor4D | undefined;
      try {
        const clean = await classifyTensor(pixels, w);
        direction = fgsmDirection(pixels, w, clean.predictedIndex);
        return {
          clean,
          pixels: Float32Array.from(await pixels.data()),
          direction: Float32Array.from(await direction.data()),
          shape: pixels.shape,
        };
      } finally {
        pixels.dispose();
        direction?.dispose();
      }
    })().catch((error: unknown) => {
      preparedImages.delete(source);
      throw error;
    });
    preparedImages.set(source, pending);
  }
  return pending;
}

export async function runLiveFgsm(
  source: HTMLImageElement,
  epsilon: number,
): Promise<LiveAdversarialResult> {
  const w = await getWeights();
  const prepared = await prepareFgsm(source);
  const pixelValues = tf.tensor4d(prepared.pixels, prepared.shape);
  const direction = tf.tensor4d(prepared.direction, prepared.shape);
  let adversarialTensor: tf.Tensor4D | undefined;
  try {
    const clean = prepared.clean;
    adversarialTensor = applyFgsmDirection(pixelValues, direction, epsilon);
    const adversarial = await classifyTensor(adversarialTensor, w);
    const cleanCanvas = await tensorToCanvas(pixelValues);
    const adversarialCanvas = await tensorToCanvas(adversarialTensor);
    return { clean, adversarial, cleanCanvas, adversarialCanvas, epsilon };
  } finally {
    pixelValues.dispose();
    direction.dispose();
    adversarialTensor?.dispose();
  }
}

export interface LiveGradCamPlusPlusResult {
  classification: TfjsClassification;
  gradcam: GradCamPlusPlusResult;
}

/** Full live-Grad-CAM++ pipeline for an arbitrary uploaded image. */
export async function runLiveGradCamPlusPlus(
  source: HTMLImageElement,
  targetClassIdx?: number,
): Promise<LiveGradCamPlusPlusResult> {
  const w = await getWeights();
  const pixelValues = imageToTensorNHWC(source);

  try {
    const classification = await classifyTensor(pixelValues, w);
    const gradcam = await gradCamPlusPlus(
      pixelValues,
      w,
      targetClassIdx ?? classification.predictedIndex,
    );
    return { classification, gradcam };
  } finally {
    pixelValues.dispose();
  }
}
