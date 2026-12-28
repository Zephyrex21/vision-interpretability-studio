# Reproducible evaluation

The runner evaluates the **shipped** ONNX model, without retraining, a GPU, or an inference service. Python orchestrates preprocessing and metrics; the existing ONNX Runtime Web WASM dependency executes local model files with network fetches disabled.

## Dataset and configuration

- Source: [Fast.ai Imagenette 160 archive](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz)
- Archive SHA-256: `64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5`
- Split: validation (3,925 images), previously used for checkpoint selection
- Sample: 500 images, 50 per class, seed 42; 30 balanced attribution examples
- Byte-identical bundled demo images are skipped during fresh sampling. This is not perceptual duplicate detection.
- Model and classifier weight hashes, environment versions, individual filenames and SHA-256 hashes are in the JSON report. Dataset images are not committed.

## Reproduce

Requires Python 3.11+ and Node 24 (or Node >=22.18 for the parity script). From the repo root:

```bash
cd apps/web && npm ci && cd ../..
python -m pip install -r ml/evaluation/requirements.txt
python ml/evaluation/evaluate.py \
  --dataset-root /path/to/imagenette2-160/val \
  --manifest ml/evaluation/results/imagenette-val-500.json \
  --explain 30 --output /tmp/vision-evaluation.json \
  --parity-dir /tmp/vision-parity
node apps/web/scripts/evaluation-parity.mjs \
  /tmp/vision-parity /tmp/vision-parity.json
```

Omit `--manifest` to resample deterministically with `--limit 500 --seed 42`. Set `--limit 0` for the full split; set `--explain 0` to run classification only. For a local smoke test without dataset downloads, omit `--dataset-root` and `--manifest` (bundled demos only).

## Protocol

Classification reports top-1 accuracy, per-class precision/recall/F1, macro metrics, confusion matrix, 10-bin ECE, multiclass Brier score, negative log-likelihood, predictions and probabilities. Preprocessing is PIL bilinear resize to shortest side 182, center crop 160, RGB CHW float32 in [0,1]; normalization is part of the model.

Attribution compares Grad-CAM, the stable Grad-CAM++ formulation for this GAP/linear head, and seeded random patch ordering on identical images and original predicted targets. Five equal masking steps use the same 5×5 grid with a gray (0.5) baseline. Insertion AUC is higher-is-better; deletion AUC is lower-is-better. Flip similarity compares horizontally realigned normalized maps. The parity script compares actual logits for identical preprocessed inputs, with a 1e-4 maximum error gate and a tensor-count check.

## Results and caveats

- [Validation benchmark](results/imagenette-val-500.md)
- [Exact manifest, predictions, curves and metrics](results/imagenette-val-500.json)
- [ONNX / TensorFlow.js parity](results/imagenette-parity-5.json)

The new balanced sample yielded 96% accuracy; the notebook's reported 88.2% validation accuracy has not been reconciled with this sample. The results are not independent test evidence, and no accuracy improvement from retraining is claimed. Attribution metrics depend on the mask baseline and resolution; no OOD dataset or browser end-to-end latency was measured. The JSON runtime values are batch-normalized local inference timings, not browser benchmarks.
