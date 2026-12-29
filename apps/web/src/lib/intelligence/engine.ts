import { MODELS, MODEL_LABELS } from '../models/registry';
import type { ModelId } from '../models/registry';
import { uncertainty, projectPca, distance } from './math';
import scientific from '../../data/scientificValidation.json';
import { SAMPLE_IMAGES, sampleImageUrl } from '../../data/sampleImages';

export async function auditImage(
  url: string,
  target: number | null,
  signal: AbortSignal,
  progress: (s: string) => void,
) {
  const [
    { loadImageElement, drawModelInputCanvas },
    { classifyModelCropWithGradCam, testAttributionRegions, classifyPreparedCrop },
  ] = await Promise.all([import('../onnx/preprocess'), import('../onnx/inference')]);
  const source = await loadImageElement(url);
  signal.throwIfAborted();
  const crop = drawModelInputCanvas(source);
  progress('Running ResNet-18 and activation map');
  const base = await classifyModelCropWithGradCam(crop, target ?? undefined);
  signal.throwIfAborted();
  const selected = base.targetClassIndex,
    baseline = base.classification.probabilities[selected];
  progress('Testing equal-area high and low activation masks');
  const region = await testAttributionRegions(crop, base, signal);
  progress('Testing 50% brightness intervention');
  const dark = document.createElement('canvas');
  dark.width = dark.height = 160;
  const ctx = dark.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');
  ctx.drawImage(crop, 0, 0);
  ctx.fillStyle = 'rgba(0,0,0,0.5)';
  ctx.fillRect(0, 0, 160, 160);
  const changed = await classifyPreparedCrop(dark, signal);
  const models = [
    { name: 'ResNet-18', prediction: base.classification.predictedLabel, score: baseline },
  ];
  for (const id of ['compact-cnn', 'pooled-mlp'] as ModelId[]) {
    progress('Comparing ' + MODELS[id].name);
    const p = await MODELS[id].predict(source);
    signal.throwIfAborted();
    models.push({
      name: MODELS[id].name,
      prediction: MODEL_LABELS[p.predictedIndex],
      score: p.probabilities[selected],
    });
  }
  const u = uncertainty(base.classification.probabilities, scientific.policy?.threshold ?? null);
  return {
    protocol: 'resnet18-audit-v1',
    targetIndex: selected,
    target: MODEL_LABELS[selected],
    prediction: base.classification.predictedLabel,
    confidence: u.confidence,
    entropy: u.entropy,
    abstain: u.abstain,
    threshold: scientific.policy?.threshold ?? null,
    baseline,
    region: region
      ? {
          high: region.high.score,
          low: region.low.score,
          coverage: region.plan.coverage,
          tiedBoundary: region.plan.tiedBoundary,
          highPrediction: region.high.prediction,
          lowPrediction: region.low.prediction,
        }
      : null,
    dark: { score: changed.probabilities[selected], prediction: changed.predictedLabel },
    models,
  };
}
export type AuditResult = Awaited<ReturnType<typeof auditImage>>;

export async function probeUnknown(signal: AbortSignal, progress: (s: string) => void) {
  const { classifyPreparedCrop } = await import('../onnx/inference');
  const patterns = ['Uniform gray', 'Checkerboard', 'Seeded RGB noise'];
  const results = [];
  for (const pattern of patterns) {
    signal.throwIfAborted();
    progress('Testing ' + pattern);
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 160;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas unavailable');
    const im = ctx.createImageData(160, 160);
    let state = 42;
    for (let i = 0; i < 160 * 160; i++) {
      const checker = ((Math.floor(i / 160 / 10) + Math.floor((i % 160) / 10)) % 2) * 255;
      for (let c = 0; c < 3; c++) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        im.data[i * 4 + c] =
          pattern === 'Uniform gray' ? 127 : pattern === 'Checkerboard' ? checker : state >>> 24;
      }
      im.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    const p = await classifyPreparedCrop(canvas, signal);
    const u = uncertainty(p.probabilities, scientific.policy?.threshold ?? null);
    results.push({ pattern, prediction: p.predictedLabel, ...u });
  }
  return results;
}

export async function featureJourney(
  url: string,
  name: string,
  signal: AbortSignal,
  progress: (s: string) => void,
) {
  const [{ loadImageElement }, { extractEmbedding }] = await Promise.all([
    import('../onnx/preprocess'),
    import('../onnx/inference'),
  ]);
  const sources = [
    { name: 'Current: ' + name, url, label: null },
    ...SAMPLE_IMAGES.map((s) => ({
      name: s.label,
      url: sampleImageUrl(s.filename),
      label: s.label,
    })),
  ];
  const entries: { name: string; label: string | null; prediction: string; vector: number[] }[] =
    [];
  for (let i = 0; i < sources.length; i++) {
    signal.throwIfAborted();
    progress('Extracting feature vector ' + (i + 1) + ' / ' + sources.length);
    const source = sources[i],
      result = await extractEmbedding(await loadImageElement(source.url), signal);
    entries.push({
      name: source.name,
      label: source.label,
      prediction: result.classification.predictedLabel,
      vector: result.vector,
    });
  }
  const projection = projectPca(entries.map((e) => e.vector));
  const neighbors = entries
    .slice(1)
    .map((e, i) => ({
      name: e.name,
      index: i + 1,
      distance: distance(entries[0].vector, e.vector),
    }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3);
  return {
    dimensions: entries[0].vector.length,
    points: entries.map(({ name, label, prediction }, i) => ({
      name,
      label,
      prediction,
      x: projection.points[i][0],
      y: projection.points[i][1],
    })),
    explained: projection.explained,
    neighbors,
  };
}
