# Vision Interpretability Studio — engineering case study

[Live studio](https://vision-interpretability-studio.vercel.app/) · [Source](https://github.com/Zephyrex21/vision-interpretability-studio) · [Model cards](docs/MODEL_CARDS.md) · [Demo walkthrough](docs/DEMO_GUIDE.md)

## Problem

A heatmap alone does not explain why a classifier predicted a particular class, whether an explanation is useful, or whether the classifier is reliable. This project turns a scratch-trained Imagenette ResNet-18 into a browser-native workbench for inspecting model outputs, comparing explanations, and testing model behavior without an image-upload or inference API.

## Engineering decisions

1. **Forward-only explainability.** ONNX Runtime Web is used for inference. For a network ending in global average pooling and a single linear layer, the class-logit gradient with respect to each last-layer spatial activation is its class weight divided by spatial area. The positive scale cancels under normalization. Therefore, CAM computes the normalized Grad-CAM map using one exposed activation tensor and the trained classifier weights. No browser backpropagation is required for this special architecture.
2. **Graph outputs and real gradients.** The ONNX export exposes intermediate stages for layer-energy visualizations. A manually ported TensorFlow.js model enables input-gradient FGSM and Integrated Gradients; Grad-CAM++ uses the documented stable closed form for this head. Static gallery results are labeled separately from live experiments. Black-box occlusion instead uses repeated inference.
3. **Shared experiment identity.** Image and applicable class targets persist across tool navigation. Stale image requests cannot overwrite the current experiment. Completed results record settings and model provenance, and session export excludes image pixels.
4. **Counterfactual evidence.** Equal-area masks on the same model crop test the chosen class score in highly versus weakly highlighted regions. This fixes a common problem with interpreting heatmaps: an unchanged selected target and comparable mask area matter. Divergent outcomes are shown rather than suppressed.
5. **Trade-off analysis.** A compact CNN and pooled MLP share the label space and validation samples. Their lower accuracy is useful evidence of model-capacity trade-offs, not a claim that they replace the primary model.
6. **Performance and privacy.** Lazy code and model assets, single-thread WASM fallback and session caching avoid a mandatory backend. Static route bundle budgets prevent eager acquisition of inference code on reading routes.

## Measured results

| Question | Evidence |
| --- | --- |
| How accurate is the main model? | 480/500 (96.0%) on a balanced checkpoint-selection validation subset; original notebook reported 88.2% under a different protocol. |
| Do the ported runtime outputs agree? | 5/5 identical argmax predictions; max absolute logit error 7.63e-6 on identical preprocessed inputs. |
| Are attribution rankings useful in this masking protocol? | Grad-CAM insertion/deletion AUC 0.7270/0.3761 versus seeded random 0.5643/0.5343, 30 images. |
| Can a highlight mask change a score? | English springer demo: selected score 82.39% to 0.22% with high-activation cells masked; equal-area low-activation mask increased it to 97.87%. |
| Are high model scores reliable under corruption? | Strong box blur: 30% accuracy and 82.1% mean top score across 20 validation images; 4/8 high-score predictions wrong. |
| What is the cost of reading the app? | Static homepage JS/CSS gzip-9 size 206.4 → 133.3 KiB (35.4% reduction); Research 219.3 → 148.3 KiB (32.4%). |

Sources: [classification and attribution](ml/evaluation/README.md), [decision evidence](ml/decision_evidence/README.md), [reliability](ml/reliability/README.md), [model comparison](ml/compact_cnn/README.md), [runtime and bundle methodology](docs/ROADMAP_V2.md).

## Lessons and limitations

A single attractive saliency example does not establish faithfulness. Probability scores are not guarantees; perturbation visibility is subjective, and corruption can affect labels. The frozen evidence is limited to validation data, selected pilots and controlled protocols, not a generalization, fairness, OOD, or independent test study. Browser decoding can differ from PIL. The size reductions are static asset measurements, not real-device latency or Lighthouse ratings.

The project demonstrates ML training and export, first-principles explanation math, model parity, frontend engineering, robustness experiments, and reproducibility. Next research priorities are an independent labeled split, CNN-specific attribution metrics and independent user evaluation.

## Stack

React · TypeScript · Vite · ONNX Runtime Web · TensorFlow.js · PyTorch · NumPy · Vitest · Playwright · GitHub Actions · Vercel.
