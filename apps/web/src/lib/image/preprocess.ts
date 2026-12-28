export const MODEL_IMG_SIZE = 160;

type ImageSource = HTMLImageElement | HTMLCanvasElement;

function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  return value - floor === 0.5 ? floor + (floor % 2) : Math.round(value);
}

/** Map torchvision Resize(int(size * 1.14)) + CenterCrop(size) to source coordinates.
 * Browser interpolation is not guaranteed pixel-identical to torchvision/Pillow. */
export function evaluationCrop(width: number, height: number, size = MODEL_IMG_SIZE) {
  if (!(width > 0 && height > 0 && size > 0)) throw new Error('Invalid image dimensions');
  const short = Math.floor(size * 1.14);
  const ratio = short / Math.min(width, height);
  const resizedWidth = Math.floor(width * ratio + 1e-8);
  const resizedHeight = Math.floor(height * ratio + 1e-8);
  return {
    x: (roundHalfEven((resizedWidth - size) / 2) * width) / resizedWidth,
    y: (roundHalfEven((resizedHeight - size) / 2) * height) / resizedHeight,
    width: (size * width) / resizedWidth,
    height: (size * height) / resizedHeight,
  };
}

/** Shared model input for ONNX, TF.js and overlays; normalization is in the model. */
export function drawModelInputCanvas(source: ImageSource, size = MODEL_IMG_SIZE) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not acquire 2D canvas context for preprocessing');
  const width = 'naturalWidth' in source ? source.naturalWidth : source.width;
  const height = 'naturalHeight' in source ? source.naturalHeight : source.height;
  const crop = evaluationCrop(width, height, size);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, crop.x, crop.y, crop.width, crop.height, 0, 0, size, size);
  return canvas;
}
