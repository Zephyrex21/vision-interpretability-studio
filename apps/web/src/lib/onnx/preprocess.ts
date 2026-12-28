import { ort } from './session';

import { drawModelInputCanvas, MODEL_IMG_SIZE } from '../image/preprocess';

export { drawModelInputCanvas, MODEL_IMG_SIZE };

/** Convert an already-preprocessed canvas without applying another crop. */
export function modelCanvasToTensor(canvas: HTMLCanvasElement): ort.Tensor {
  const { width, height } = canvas;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not acquire 2D canvas context');
  const { data } = ctx.getImageData(0, 0, width, height);
  const plane = width * height;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    chw[i] = data[i * 4] / 255;
    chw[plane + i] = data[i * 4 + 1] / 255;
    chw[2 * plane + i] = data[i * 4 + 2] / 255;
  }
  return new ort.Tensor('float32', chw, [1, 3, height, width]);
}

export async function imageToTensor(
  source: HTMLImageElement | HTMLCanvasElement,
  size = MODEL_IMG_SIZE,
): Promise<ort.Tensor> {
  return modelCanvasToTensor(drawModelInputCanvas(source, size));
}

/** Loads an <img> element from a URL and resolves once it's decoded. */
export function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${src}`));
    img.src = src;
  });
}
