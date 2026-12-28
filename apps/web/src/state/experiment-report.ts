import labels from '../data/classLabels.json';
import type { Experiment } from './workbench-context';

export function experimentReport(history: Experiment[]) {
  return {
    schemaVersion: 1,
    exportedAt: new Date().toISOString(),
    project: 'Vision Interpretability Studio',
    protocol: {
      dataset: 'Imagenette (10 classes)',
      classLabels: labels,
      resizeShortSide: 182,
      centerCrop: 160,
      modelAssets: {
        'model_gradcam.onnx': 'adfef63498edaaa6b263aabcf647b5139dac1d0be25aaeaa38f9580f6ec09963',
        'tfjs/manifest.json': 'dfd6c089a3fc0aa0c61da0a0880b67489a6358a527cc471743a3fd9ea4e0ad71',
        'tfjs/weights.bin': 'dd8b0d6e8a4674f83e6a2b1e1d58e3702d4927aeaf19892244b2a0a7097ad3ed',
        'compact-cnn.json': 'd5ae8eb532985cba8bebadbb7b1d2255da5ce226d249b53d036894c33ff2a4d4',
        'pooled-mlp.json': '023b5115b38a4a2c116abc6705c826a3f0c3e4dcbe921b041519848e97398fb7',
      },
      note: 'Scores are model outputs, not calibrated certainty. Browser interpolation may differ from PIL. Uploaded image names are included; image pixels are not included. Precomputed galleries are excluded.',
    },
    experiments: history,
  };
}
export function reportMarkdown(report: ReturnType<typeof experimentReport>) {
  // Indented JSON blocks cannot be broken by a filename containing Markdown.
  return (
    '# Vision Interpretability Studio — session report\n\n' +
    'Exported: ' +
    report.exportedAt +
    '\n\n' +
    report.protocol.note +
    '\n\n' +
    '## Reproduction protocol\n\n' +
    JSON.stringify(report.protocol, null, 2)
      .split('\n')
      .map((line) => '    ' + line)
      .join('\n') +
    report.experiments
      .map(
        (entry) =>
          '\n\n## Experiment ' +
          entry.id +
          '\n\n' +
          JSON.stringify(entry, null, 2)
            .split('\n')
            .map((line) => '    ' + line)
            .join('\n'),
      )
      .join('') +
    '\n'
  );
}
