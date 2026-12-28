# Pooled MLP — model card

A deliberately small, same-label comparison model trained from scratch. It is not a replacement for ResNet-18 and does not claim high accuracy.

| Property | Value |
| --- | --- |
| Dataset | Imagenette 160, original train split |
| Training | Seed 42, 500 images per class, 5,000 total |
| Inputs | Shared 160×160 crop; 8×8 spatial cells, RGB means and horizontal/vertical grayscale edge magnitude |
| Architecture | 320 standardized features → 32 ReLU units → 10 logits |
| Training algorithm | sklearn MLPClassifier (Adam, 100 iterations, batch size 128) |
| Export | JSON, 224,390 bytes; local JavaScript forward pass |
| Validation | Exact same 500-image manifest as ResNet-18 (Phase 2) |
| Top-1 accuracy | 49.6% (248/500) |
| Macro F1 | 0.4918 |

The training optimizer reached its iteration limit without a convergence guarantee. The weak baseline is scientifically useful for comparing model decisions under a common label space and crop. It is not a pretrained CNN; no third-party model weights were imported. The original dataset is not committed. The archive provenance is documented in [evaluation](../evaluation/README.md).

The exported artifact hash, training filename/label manifest, environment, confusion matrix, calibration and Python logit fixtures are in [results.json](results.json). JS regression tests compare logits on five real-image feature vectors. PIL and browser interpolation may differ.

## Reproduce

From the repository root with Python 3.11+ and the Imagenette 160 archive extracted:

```bash
python -m pip install -r ml/evaluation/requirements.txt scikit-learn
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ml/baseline/train.py \
  --train /path/to/imagenette2-160/train \
  --val /path/to/imagenette2-160/val
```

The script overwrites the model and result files. Keep the exact archived artifact and manifest for reproducing reported results. There is no independent test or OOD evaluation.

## Explainability capabilities

Pooled MLP exposes class probabilities only. Grad-CAM requires spatial convolutional activations; the current Integrated Gradients adapter is ResNet-specific. Both methods are explicitly disabled for this baseline rather than displaying invented heatmaps.

The local [ResNet IG smoke report](ig-smoke.json) uses a synthetic constant RGB input and four integration intervals: finite attributions, logit change 0.7561, signed sum 0.7011, absolute residual 0.0550, and tensor count 46 before/after. This verifies gradient execution and disposal, not dataset-level completeness. Higher integration resolution can reduce quadrature error but costs more compute.
