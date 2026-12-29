<p align="center">
  <img src="docs/banner.svg" alt="Vision Interpretability Studio — computer vision, explainability and model reliability" width="100%">
</p>

<p align="center">
  <strong>A browser-native research workbench for understanding how a vision model makes decisions.</strong>
</p>

<p align="center">
  <a href="https://vision-interpretability-studio.vercel.app"><strong>Live Studio</strong></a> ·
  <a href="ml/evaluation/results/imagenette-val-500.md">Benchmark</a> ·
  <a href="CASE_STUDY.md">Engineering case study</a> ·
  <a href="docs/MODEL_CARDS.md">Model cards</a> ·
  <a href="docs/DEMO_GUIDE.md">Demo guide</a> ·
  <a href="docs/ROADMAP_V2.md">Roadmap</a>
</p>

<p align="center">
  <a href="https://github.com/Zephyrex21/vision-interpretability-studio/actions/workflows/ci.yml"><img src="https://github.com/Zephyrex21/vision-interpretability-studio/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-818cf8?style=flat-square" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Inference-ONNX%20%2B%20TF.js-6366f1?style=flat-square" alt="ONNX and TensorFlow.js">
  <img src="https://img.shields.io/badge/Processing-On%20device-0d9488?style=flat-square" alt="On-device processing">
</p>

---

## Release candidate

**1.0.0-rc.1** · [Changelog](CHANGELOG.md) · [Release checklist](docs/RELEASE_CHECKLIST.md). The source-level candidate is not a stable release or a published GitHub tag.

**Verified release candidate:** [Phase 11 commit](https://github.com/Zephyrex21/vision-interpretability-studio/commit/9492d4d3abeafcc85e9cfb4ea0aaed9120e8d99b) passed [all three CI jobs](https://github.com/Zephyrex21/vision-interpretability-studio/actions/runs/52337273017); the production alias served this exact commit as READY on 29 December 2026 (IST). **87 web unit tests, 18 Python regression tests, 16 browser tests passed; one desktop-only skip of a touch-specific assertion.** The separate production smoke workflow has not yet been run on this candidate.

## Intelligence Lab — phases 12–18

[Open Intelligence Lab](https://vision-interpretability-studio.vercel.app/app?tab=intelligence) · [Methods and limitations](docs/INTELLIGENCE_LAB.md)

Seven integrated workflows: scientific intervals and selective classification; automated fixed-target audits; unfamiliar-input stress probes; 512-dimensional feature exploration; compatible local ONNX model import; device runtime profiling, including optional WebGPU and a WASM worker; and opt-in experiment history with JSON export. All inference runs locally. The 500-image validation snapshot gives 96.0% accuracy (stratified bootstrap 95% interval: 94.4–97.6%); this is not independently held-out test evidence. A threshold of 0.70 selected on 250 calibration records yields 97.08% accuracy among 240 accepted of 250 separate validation records (96% coverage). The three synthetic probes do not establish natural OOD detection performance. No new trained model, quantized artifact, or GPU speedup is claimed.

## Research evidence extension

[Research evaluation report](docs/RESEARCH_EVIDENCE.md) · [Raw external OOD predictions](ml/scientific/ood-digits.json)

A real 300-example UCI handwritten digit far-OOD benchmark measures entropy AUROC **0.9588** (95% interval 0.9450–0.9708); the existing confidence rule still accepts **86/300** unknown inputs. Four paired CAM-vs-random comparisons on 30 archived validation examples have positive mean AUC benefits and Holm-adjusted sign-test p-values below 0.05. Calibration-only temperature fitting reduces held-subset ECE from 2.38% to 1.20%, without changing live inference. These are bounded, reproducible findings, not independent in-domain accuracy or natural-image OOD performance.

## Overview

Vision Interpretability Studio exposes the internal behavior of a trained ResNet-18 through eight interactive inspection workflows, a research dashboard and a new Intelligence Lab. Instead of returning only a class label, it lets users investigate activation regions, feature representations, explanation differences and sensitivity to image perturbations.

Inference operates locally in the browser without an image-upload API or inference backend. The application combines an exported ONNX model with a gradient-capable TensorFlow.js implementation of the same network.

| Workbench | Models | Benchmark | Homepage assets |
| :---: | :---: | :---: | :---: |
| 10 workflows | 3 trained classifiers | 500 validation images | 35.4% smaller static JS/CSS |

### Explore in your browser

- [Explain a prediction](https://vision-interpretability-studio.vercel.app/app?tab=gradcam) — then test whether highlighted regions affect the selected score.
- [Test an intervention](https://vision-interpretability-studio.vercel.app/app?tab=what-if) — mask a region or change image quality and compare predictions.
- [Compare models](https://vision-interpretability-studio.vercel.app/app?tab=model-lab) — compare the three classifiers on a common input.
- [Read the research evidence](https://vision-interpretability-studio.vercel.app/app?tab=research) — explore the recorded results without downloading model weights.

For a structured walkthrough, follow the [two-to-three-minute demo guide](docs/DEMO_GUIDE.md).

## Research evidence

The evaluation runner measures the shipped model on a reproducible, class-balanced sample of Imagenette validation images (seed 42, 50 per class).

| Classification · 500 images | Measured result |
| :--- | ---: |
| Top-1 accuracy | **96.00%** (480/500) |
| Macro F1 | 0.9600 |
| Macro recall | 0.9600 |
| Expected calibration error (10 bins) | 0.0202 |
| Multiclass Brier score | 0.0647 |
| Negative log-likelihood | 0.1461 |

| Attribution · 30 images | Insertion AUC ↑ | Deletion AUC ↓ | Flip similarity ↑ |
| :--- | ---: | ---: | ---: |
| Grad-CAM | **0.7270** | **0.3761** | 0.8503 |
| Grad-CAM++ | 0.7231 | 0.3931 | 0.8450 |
| Seeded random baseline | 0.5643 | 0.5343 | — |

Both class-activation methods outperform random ordering under the specified gray-patch perturbation protocol. ONNX WASM and TF.js CPU also achieve **5/5 top-1 agreement**, with maximum absolute logit error of **7.63 × 10⁻⁶** on identical preprocessed inputs.

> **Interpretation:** the original training notebook reports 88.2% best validation accuracy. The new 96% measurement uses a different, balanced sample/evaluation protocol; it is not proof of an accuracy improvement or independent test performance. The original validation split was used for checkpoint selection. Attribution AUC is protocol-dependent and does not establish causal explanations.

[Full benchmark report](ml/evaluation/results/imagenette-val-500.md) · [Machine-readable results](ml/evaluation/results/imagenette-val-500.json) · [Numerical parity](ml/evaluation/results/imagenette-parity-5.json) · [Reproduce the benchmark](ml/evaluation/README.md)

### Robustness and runtime

Measured on validation pilots, with exact manifests:

| Stress test | Accuracy |
| :--- | ---: |
| Clean (50 images) | 96% |
| Gaussian blur, radius 3 (50 images) | 20% |
| FGSM ε=0.03 (10 images) | 20% |

The FGSM sweep had 80% conditional attack success at ε=0.03 (8/10 initially correct images); clean ONNX/TF.js prediction agreement was 10/10. A local single-thread Node WASM profile recorded warm p50/p95 of 92/148 ms and sampled peak process RSS of 277.5 MB. These are exploratory validation results and host measurements, not independent test or browser performance claims.

[Robustness protocol and results](ml/robustness/README.md)

## Explain the decision, not just the heatmap

The default Grad-CAM workbench now presents a plain-English prediction summary, runner-up and score margin, original/heatmap toggle, plus an on-demand equal-area region masking experiment. It compares the chosen class score on the original crop, most highlighted 20% masked, and least highlighted 20% masked. Research mode shows signed score changes and exact grid cells.

On an illustrative bundled English springer image (PIL/WASM offline pilot), covering high-activation cells reduced the selected class score from 82.39% to 0.22%, while the low-activation mask increased it to 97.87%. This is measured sensitivity, not proof of causality or independent test performance.

[Decision evidence protocol and examples](ml/decision_evidence/README.md)

## Counterfactual and reliability experiments

The **What if?** lab transforms the original model crop with selected-region gray masking, darkening, box blur or pixelation. It shows before/after class predictions, target-score changes, uncertainty signals and a three-strength response sweep. Every trial uses the same original image pixels and target; settings and predictions are exportable.

On a 20-image balanced validation pilot, strong box blur reduced accuracy to 30% while the mean top score remained 82.1%; four of eight predictions scoring at least 90% were wrong. On the larger frozen 500-image clean validation sample, normalized entropy had an error-ranking AUROC of 0.939. The pilot is neither independent test evidence nor an OOD benchmark.

[Counterfactual protocol and reliability report](ml/reliability/README.md)

## Research dashboard

The [Research workspace](https://vision-interpretability-studio.vercel.app/app?tab=research) organizes the committed scientific evidence into five views: overview, classification, explanations, robustness and provenance. It includes interactive three-model confusion matrices, class metrics, calibration bins, error cases, faithfulness response curves, stress-test denominators and downloadable evidence JSON. It is lazy-loaded and requires no model weights. A deterministic generator and CI tests validate source/model hashes and metric consistency.

[Research dashboard reproducibility](ml/research/README.md)

## The workbench

A shared experiment toolbar keeps the selected sample or local upload across tabs. Grad-CAM, Model Lab and live method comparison share the explanation target. Layers, occlusion and FGSM retain their own prediction/feature-based semantics; fixed galleries remain independent. The last 50 completed runs can be exported as JSON or Markdown with scores, settings, model artifact hashes and preprocessing metadata. History is session-only; image pixels are never included in the report, but local filenames are.

| Module | Purpose |
| :--- | :--- |
| **Grad-CAM** | Inspect coarse class-specific activation regions |
| **Layer Explorer** | Compare spatial activations across network depth |
| **Feature Gallery** | Explore precomputed visualizations of learned filters |
| **Adversarial Lab** | Examine prediction sensitivity under FGSM perturbations |
| **Method Comparison** | Compare live Grad-CAM and Grad-CAM++ for the same target |
| **Occlusion Analysis** | Measure confidence changes when regions are masked |
| **What if?** | Select regions, change image quality and measure real prediction changes across strengths |
| **Research** | Explore confusion matrices, calibration, faithfulness, robustness, and reproducible evidence |
| **Model Lab** | Compare ResNet-18, Compact CNN and Pooled MLP on a common crop and target; inspect CNN CAMs and ResNet Integrated Gradients |

### Multi-model comparison

| Model | Accuracy on identical 500-image validation sample | Macro F1 |
| :--- | ---: | ---: |
| ResNet-18 | 96.0% | 0.9600 |
| Compact CNN | 57.2% | 0.5680 |
| Pooled MLP (compact baseline) | 49.6% | 0.4918 |

The new **Compact CNN** is a 13,858-parameter convolutional classifier trained from scratch on the same 5,000 training files. Its 130.1 KB artifact achieved 57.2% on the frozen 500-image validation set, with 100% JavaScript/NumPy top-1 parity. It supports live class activation maps. A 30-image warm Node CPU/WASM benchmark measured p50 of 1.59 ms (CNN), 0.46 ms (MLP) and 84.53 ms (ResNet-18 ONNX); these are not browser timings. See the [model card and measured trade-offs](ml/compact_cnn/README.md).

The Pooled MLP uses 320 pooled RGB/edge features and a 32-unit hidden layer, trained on 5,000 Imagenette training images. Its 224 KB JSON artifact is loaded on demand. It is intentionally a lightweight diagnostic baseline, not a competing high-accuracy CNN. See the [model card](ml/baseline/README.md).

Model Lab also implements **Integrated Gradients** for ResNet-18: target-logit attribution against a gray baseline, trapezoidal integration, cancellation, magnitude heatmaps and signed completeness residual.

## Engineering architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Model inference and explanation architecture" width="100%">
</p>

- **ONNX Runtime Web:** standard inference, access to final convolutional activations, and a single-forward-pass equivalent of Grad-CAM for the GAP/linear classifier head.
- **TensorFlow.js:** gradient-enabled, hand-ported ResNet-18 for gradient-based explanations and adversarial perturbations.
- **Black-box occlusion:** confidence-drop maps without gradients or access to internal feature maps.
- **Evaluation pipeline:** Python metric orchestration, locally executed ONNX WASM inference, deterministic manifests and machine-readable reports.

**Stack:** React · TypeScript · Vite · ONNX Runtime Web · TensorFlow.js · PyTorch · Framer Motion · Vitest · Playwright · GitHub Actions · Vercel

## Run locally

Node.js 22.12+ (Node 24 recommended).

```bash
git clone https://github.com/Zephyrex21/vision-interpretability-studio.git
cd vision-interpretability-studio/apps/web
npm ci
npm run dev
```

Open the local URL. The first inference initializes the model and WASM runtime; subsequent loads can benefit from browser caching.

### Reproduce the evaluation

From the repository root, with web dependencies installed and the Imagenette 160 validation dataset extracted:

```bash
python -m pip install -r ml/evaluation/requirements.txt
python ml/evaluation/evaluate.py \
  --dataset-root /path/to/imagenette2-160/val \
  --manifest ml/evaluation/results/imagenette-val-500.json \
  --explain 30 --output /tmp/vision-evaluation.json \
  --parity-dir /tmp/vision-parity
node apps/web/scripts/evaluation-parity.mjs \
  /tmp/vision-parity /tmp/vision-parity.json
```

See the [evaluation protocol](ml/evaluation/README.md) for dataset provenance, metrics and limitations.

## Quality and testing

```bash
cd apps/web
npm run format:check
npm run lint
npm run test
npm run build
npx playwright install --with-deps chromium
npm run test:e2e
# After Vercel production is ready:
npm run test:production
```

| Verified Phase 11 CI gate | Result |
| :--- | :--- |
| Formatting, lint, TypeScript, production build | Passed |
| Web unit tests | 87 passed |
| Python math and evaluation tests | 18 passed |
| Playwright browser tests | 16 passed, 1 intentionally skipped (non-touch desktop) |
| Static route budgets | Passed (Home 133.3 KiB; Research 148.3 KiB gzip) |

[View the complete CI run](https://github.com/Zephyrex21/vision-interpretability-studio/actions/runs/52337273017). The full dataset benchmark is intentionally opt-in. The dedicated deployed-site smoke workflow remains a separate release gate.

## Workspace experience and performance

Tools are grouped by purpose, with a desktop analysis rail and wrapping touch-sized mobile controls. Guided examples select a real sample and activate the relevant experiment; tool URLs support browser history and deep linking. Images and experiment history remain session-local.

| Initial static route assets (gzip) | Phase 9 | Phase 10 |
| --- | ---: | ---: |
| Home | 206.4 KiB | 133.3 KiB |
| Research | 219.3 KiB | 148.3 KiB |
| Grad-CAM | 216.6 KiB | 217.7 KiB |

Reproduce with `npm run build && node scripts/bundle-report.mjs --check` from `apps/web`. These are summed gzip-9 sizes of static JS/CSS dependencies in the Vite manifest, not network timings or model downloads. Home and Research no longer pull in the inference runtime eagerly; Grad-CAM still loads its required engine. Live performance and physical-device accessibility remain to be checked.

## Repository guide

```text
apps/web/              React application and inference engines
  src/lib/             Model execution and explanation algorithms
  scripts/             Offline WASM bridge and TF.js parity
  public/models/       Exported weights and explanation assets
  e2e/                 Browser integration tests
ml/
  notebooks/           Original training and export workflow
  src/                 Python reference algorithms
  evaluation/          Reproducible evaluation, tests and results
  baseline/            Lightweight MLP training and model card
  compact_cnn/         Compact CNN training, parity and three-model benchmark
  reliability/         Counterfactual and uncertainty validation
  research/            Hash-checked dashboard generation and tests
docs/                  Architecture and development roadmap
.github/workflows/     Continuous integration
```

## Model and limitations

The original model is a ResNet-18 trained from scratch on the ten-class Imagenette dataset. The [Kaggle notebook](https://www.kaggle.com/code/saurabhrajshekhar/vision-interpretability-studio-onnx) and [repository notebook](ml/notebooks/vision_interpretability_phase1.ipynb) document training and export. The evaluation is not a claim of general-purpose image recognition, independent test accuracy, or out-of-distribution reliability. Browser/PIL interpolation can differ, and coarse activation maps are not pixel-exact causal evidence.

## Roadmap

Correctness foundations, validation benchmarking, model adapters and Integrated Gradients are implemented. Robustness sweeps, local runtime profiling and the intelligent decision guide and unified experiment workspace are implemented; three-model intelligence is implemented; counterfactual and reliability analysis is implemented; the research dashboard is implemented; the responsive workspace and guided examples are implemented; release candidate documentation and a repeatable production smoke workflow are implemented; the candidate CI and deployment verification passed. Dedicated production smoke, independent evaluation and physical-device checks remain. See the [development roadmap](docs/ROADMAP_V2.md) for acceptance gates and remaining verification.

---

<p align="center">
  Built by <a href="https://github.com/Zephyrex21">Saurabh Raj Shekhar</a> · <a href="LICENSE">MIT License</a>
</p>
