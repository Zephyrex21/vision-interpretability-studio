// Offline evaluation bridge. The existing WASM model is loaded from bytes;
// network fetch is explicitly prohibited, even for accidental runtime URLs.
import { readFile, writeFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';
import { resolve } from 'node:path';

globalThis.fetch = async () => {
  throw new Error('Network access is disabled for evaluation');
};
const ort = await import('onnxruntime-web/wasm');
ort.env.wasm.numThreads = 1;
const root = resolve(process.argv[2]);
const session = await ort.InferenceSession.create(new Uint8Array(await readFile(process.argv[3])), {
  executionProviders: ['wasm'],
  graphOptimizationLevel: 'all',
});
const inputName = session.inputNames[0];
const activation = '/backbone/layer4/layer4.1/relu_1/Relu_output_0';
console.log(
  JSON.stringify({
    ready: true,
    node: process.version,
    ort: ort.env.versions.web,
    rss_bytes: process.memoryUsage().rss,
  }),
);

try {
  for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
    const { count, withActivations } = JSON.parse(line);
    if (!Number.isInteger(count) || count < 1 || count > 128) throw new Error('Invalid batch size');
    const buf = await readFile(resolve(root, 'input.f32'));
    const input = new ort.Tensor(
      'float32',
      new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4),
      [count, 3, 160, 160],
    );
    let outputs;
    try {
      outputs = await session.run(
        { [inputName]: input },
        withActivations ? ['logits', activation] : ['logits'],
      );
      await writeFile(
        resolve(root, 'logits.f32'),
        Buffer.from(
          outputs.logits.data.buffer,
          outputs.logits.data.byteOffset,
          outputs.logits.data.byteLength,
        ),
      );
      if (withActivations) {
        const data = outputs[activation].data;
        await writeFile(
          resolve(root, 'activations.f32'),
          Buffer.from(data.buffer, data.byteOffset, data.byteLength),
        );
      }
      console.log(
        JSON.stringify({
          logits: outputs.logits.dims,
          activation: withActivations ? outputs[activation].dims : null,
          rss_bytes: process.memoryUsage().rss,
        }),
      );
    } finally {
      input.dispose();
      if (outputs) Object.values(outputs).forEach((value) => value.dispose());
    }
  }
} finally {
  await session.release();
}
