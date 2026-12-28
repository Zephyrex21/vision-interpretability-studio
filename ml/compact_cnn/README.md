# Compact CNN — model card and comparison

A small, **trained from scratch** convolutional classifier sharing the same ten Imagenette labels as the existing ResNet-18 and Pooled MLP. No third-party pretrained weights, GPU, paid service or new frontend dependencies were used. Model code and trained weight artifact are released under the repository's license; training dataset provenance is [documented separately](../evaluation/README.md).

## Architecture and data

- Shared PIL preprocessing: resize shortest side to 182, center crop 160×160.
- Average each 4×4 RGB block to obtain 40×40×3, normalize to [-1, 1].
- Three trainable 3×3 convolutions (stride 2, zero padding 1), channels 12, 24, 48, ReLU; 5×5 final map, global average pooling, 10-class linear head.
- 13,858 parameters; 130,104-byte rounded JSON artifact. The actual exported size, not just theoretical float32 size, is reported.
- Same balanced 5,000 training files and seed as Pooled MLP; 40 fixed epochs, Adam, batch 64, horizontal flip augmentation, cosine learning-rate schedule. Training was CPU-only NumPy. An initial exploratory 18-epoch run reached 55.0% validation and still had decreasing training loss; a longer fixed 40-epoch run was performed. Final validation is exploratory, not independent and not evidence of a formal hyperparameter search.
- The exact same 500-image validation manifest is hash-checked. Training file paths, labels and byte hashes are bound by the ordered training manifest digest. No dataset images are committed.

## Measured trade-off

| Model | Validation accuracy | Macro F1 | Artifact size (decimal) | Warm p50 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 96.0% | 0.9600 | 44.72 MB ONNX | 84.53 ms |
| Compact CNN | 57.2% | 0.5680 | 130.10 KB | 1.59 ms |
| Pooled MLP | 49.6% | 0.4918 | 224.39 KB | 0.46 ms |

Compact CNN correctly classified 286/500, versus 248/500 for the MLP. It is much less accurate than ResNet-18 and slower than the MLP in this local runtime measurement. ResNet's TF.js explanation asset is excluded from its ONNX classification size; the two small models use local JavaScript. Warm timing uses 30 identical preprepared crops on a single host, excluding model loading and image decoding; no browser or device-wide speed claims follow from this. ResNet full metrics come from the original frozen manifest; 30 actual ONNX replays agreed with those predictions. The two smaller models were re-evaluated in JS on all 500.

| Pair | Agreement | Disagreement |
| --- | ---: | ---: |
| ResNet / CNN | 285/500 | 215/500 |
| ResNet / MLP | 251/500 | 249/500 |
| CNN / MLP | 228/500 | 272/500 |

Accuracy and agreement are different quantities. The models learn different representations, but individual prediction differences do not establish causal reasons or guarantee correctness.

## Verification and reproducibility

- [Training report](results.json): fixed configuration, hashes, training curves, metrics and Python logits.
- [Benchmark](benchmark.json): 500-image JavaScript top-1 parity with NumPy (100%), first-five max logit error 1.41e-6, classification metrics, paired agreement, host and timing metadata.
- [Synthetic parity](synthetic-parity.json): exact deterministic RGB crop, independent NumPy logits and CAM fixture, tested against the browser math module.
- CNN's final convolution + global pooling + linear head supports class activation mapping (equivalent here to Grad-CAM up to scaling). The 5×5 positive response map is coarse and not causal proof. Integrated Gradients is not implemented for this architecture.

Run from the repository root using Python 3.11+ and Node 24:

```bash
python -m pip install -r ml/evaluation/requirements.txt
cd apps/web && npm ci && cd ../..
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python ml/compact_cnn/train.py \
  --train /path/to/imagenette2-160/train --val /path/to/imagenette2-160/val
python ml/compact_cnn/benchmark.py --val /path/to/imagenette2-160/val
```

Training overwrites the weights and report; retain the committed artifact for exact replay. Browser PIL interpolation may differ. Independent held-out evaluation, OOD behavior, browser performance and CNN-specific faithfulness are future work.
