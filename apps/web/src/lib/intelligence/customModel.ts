import { ort } from '../onnx/session';
import { drawModelInputCanvas, modelCanvasToTensor } from '../onnx/preprocess';
import { probabilities, topIndex } from './math';

export async function inspectCustom(
  file: File,
  source: HTMLImageElement,
  labels: string[],
  size: number,
  signal: AbortSignal,
) {
  if (file.size > 64 * 1024 * 1024 || file.size === 0 || !file.name.toLowerCase().endsWith('.onnx'))
    throw new Error('Select a self-contained ONNX file, at most 64 MiB');
  if (
    !Number.isInteger(size) ||
    size < 32 ||
    size > 512 ||
    labels.length < 2 ||
    labels.length > 1000 ||
    new Set(labels).size !== labels.length
  )
    throw new Error('Provide a valid square input size and unique label order');
  const data = await file.arrayBuffer();
  signal.throwIfAborted();
  const sha256 = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
  const session = await ort.InferenceSession.create(new Uint8Array(data), {
    executionProviders: ['wasm'],
  });
  try {
    signal.throwIfAborted();
    const meta = session.inputMetadata[0],
      out = session.outputMetadata[0];
    if (
      session.inputNames.length !== 1 ||
      session.outputNames.length !== 1 ||
      !meta?.isTensor ||
      meta.type !== 'float32' ||
      meta.shape.length !== 4 ||
      meta.shape.some((value, i) => typeof value === 'number' && value !== [1, 3, size, size][i]) ||
      !out?.isTensor ||
      out.type !== 'float32'
    )
      throw new Error('Requires one float32 NCHW input and one float32 logits output');
    const tensor = modelCanvasToTensor(drawModelInputCanvas(source, size));
    let outputs: ort.InferenceSession.ReturnType | undefined;
    try {
      const start = performance.now();
      outputs = await session.run({ [session.inputNames[0]]: tensor });
      signal.throwIfAborted();
      const result = outputs[session.outputNames[0]];
      if (result.dims.length !== 2 || result.dims[0] !== 1 || result.dims[1] !== labels.length)
        throw new Error('Expected logits shape [1, number of supplied labels]');
      const p = probabilities(Array.from(result.data as Float32Array)),
        index = topIndex(p);
      return {
        name: file.name,
        sha256,
        bytes: file.size,
        input: meta.shape,
        output: result.dims,
        labels,
        prediction: labels[index],
        probabilities: p,
        latencyMs: performance.now() - start,
        preprocess:
          'RGB NCHW [0,1], shortest-side resize and center crop; normalization must be inside model',
      };
    } finally {
      tensor.dispose();
      if (outputs) Object.values(outputs).forEach((t) => t.dispose());
    }
  } finally {
    await session.release();
  }
}
