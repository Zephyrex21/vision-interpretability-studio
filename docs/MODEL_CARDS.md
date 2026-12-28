# Model cards

Release candidate 1.0.0-rc.1 · Vision Interpretability Studio

All three classifiers are trained on the ten-class Imagenette task. They accept a shared 160×160 center crop, with architecture-specific feature extraction or normalization. They are not general-purpose image classifiers; any out-of-label input is still forced into one of the ten classes.

## Comparison at a glance

| Property | ResNet-18 | Compact CNN | Pooled MLP |
| --- | --- | --- | --- |
| Purpose | Primary research model | Small spatial model | Deliberately weak baseline |
| Architecture | Residual convolutional network, GAP, linear head | Three strided convolutions, GAP, linear head | 320 pooled features, 32 ReLU units, 10 logits |
| Training | From scratch; 25 epochs in original notebook | From scratch; 5,000 examples, 40 epochs | From scratch; 5,000 examples, up to 100 optimizer iterations |
| Runtime | ONNX WASM; separate TF.js port for gradients | JavaScript | JavaScript |
| Top-1, shared validation | 96.0% (480/500) | 57.2% (286/500) | 49.6% (248/500) |
| Macro F1 | 0.9600 | 0.5680 | 0.4918 |
| Classifier artifact | 44,719,522 bytes | 130,104 bytes | 224,390 bytes |
| Supported live attribution in Model Lab | CAM/Grad-CAM, Integrated Gradients | CAM/Grad-CAM | None |

The reported original ResNet validation score was 88.2%. The 96% later result uses a balanced subset of a checkpoint-selection split; the difference is unreconciled. **Neither result is an independent test**, and lower accuracy of a deliberately small baseline is not a deployment recommendation. Class probabilities are not guaranteed calibrated confidence.

## ResNet-18

- **Author and origin:** Saurabh Raj Shekhar; original [training/export notebook](../ml/notebooks/vision_interpretability_phase1.ipynb), exported ONNX graph with exposed activation maps, accompanying TensorFlow.js port.
- **Input:** RGB center crop following shortest-side resize; CHW floats in [0,1] with normalization in the model.
- **Explanation support:** class-activation mapping mathematically equivalent up to normalization to Grad-CAM for the GAP + linear head, layer-energy maps, black-box occlusion, stable Grad-CAM++ and gradient-based Integrated Gradients/FGSM via TF.js.
- **Evaluation:** [500-image report](../ml/evaluation/results/imagenette-val-500.md), [ONNX/TF.js parity](../ml/evaluation/results/imagenette-parity-5.json), [robustness sweep](../ml/robustness/README.md).
- **Artifact identity:** [frozen benchmark manifest](../ml/compact_cnn/benchmark.json). The ONNX classifier size excludes separate TF.js weights and WASM runtime assets.
- **Known limitations:** spatial maps are coarse and non-causal; brittle under strong perturbation; calibration and uncertainty behavior have only been studied on recorded validation protocols.

## Compact CNN

See the [detailed model card](../ml/compact_cnn/README.md), [training report](../ml/compact_cnn/results.json) and [shared benchmark](../ml/compact_cnn/benchmark.json). This model uses RGB block pooling, three learned convolutional layers and a linear classifier. It has 13,858 parameters and supports coarse 5×5 class-activation maps. Its low measured validation accuracy and limited representation capacity make it unsuitable for high-stakes prediction. No CNN-specific attribution faithfulness evaluation or independent test is available.

## Pooled MLP

See the [detailed model card](../ml/baseline/README.md) and [training report](../ml/baseline/results.json). Its spatial pooling discards fine detail and its small hidden layer restricts representation learning. Optimizer convergence was not guaranteed. The model deliberately provides only classification, with unsupported attribution methods disabled rather than simulated.

## Intended use and safety

Educational ML inspection, reproducible comparison, research-protocol exploration and demonstrations using consented or publicly available inputs. Not intended for medical, identity, safety, surveillance, or other high-stakes decisions. No demographic fairness audit, independent test set, general-purpose recognition benchmark or OOD detector is available. Perturbation sensitivity is evidence about the model under a specific intervention, not proof of why it reasons.

The app processes selected image pixels in the browser. Session reports may include local filenames and prediction metadata, not the raw uploaded image. Users should inspect exports before sharing. Model artifacts and code are distributed under the repository license; dataset provenance and any upstream terms must be reviewed separately.

## Reproduction

Start with the [evaluation protocol](../ml/evaluation/README.md), then follow [research snapshot verification](../ml/research/README.md). Model selection, dataset manifests, preprocessing, exact hashes, runtime scope and evaluation limitations are documented in the underlying reports. Re-running training can overwrite the committed weights; retain a copy before experimentation.
