import * as tf from '@tensorflow/tfjs';

import { drawModelInputCanvas, MODEL_IMG_SIZE } from '../image/preprocess';

export const TFJS_IMG_SIZE = MODEL_IMG_SIZE;

/** Same model pixels as ONNX, with TF.js-native NHWC layout. */
export function imageToTensorNHWC(
  source: HTMLImageElement | HTMLCanvasElement,
  size = TFJS_IMG_SIZE,
): tf.Tensor4D {
  const canvas = drawModelInputCanvas(source, size);
  return tf.tidy(() => {
    const pixels = tf.browser.fromPixels(canvas, 3); // [H, W, 3] uint8
    const floatPixels = pixels.toFloat().div(255); // [0, 1]
    return floatPixels.expandDims(0) as tf.Tensor4D; // [1, H, W, 3]
  });
}
