# Vision Interpretability Studio — flagship roadmap

Status: **Phases 0–18 implementation delivered in source; external scientific evidence and device verification outstanding**
Baseline: `354123799bfd895c075c95cc175a0f83b8e6df94` (15 Aug 2026; recorded CI succeeded)  
Prepared: 28 Dec 2026

## Product goal

A reproducible, privacy-first computer-vision explainability and reliability workbench, not an LLM wrapper. Preserve the existing working six-tab studio, custom ResNet-18, ONNX Runtime Web + TensorFlow.js, React/TypeScript/Vite, static deployment, and Python reference implementations. Extend incrementally; no framework migration, backend, paid inference API, or retraining unless evidence requires it.

### Evidence at baseline

- Repository reports 88.2% best validation accuracy on Imagenette; **not independently reproduced**. Notebook uses a fixed seed, 25 epochs and a scratch ResNet-18.
- Repository reports PyTorch/ONNX max logit error 2.3e-5 and ONNX/TF.js max logit error 6e-6 on limited samples; expand the measured parity scope.
- FGSM sample metadata reports 4/10 prediction flips at epsilon=0.03; this is illustrative, not a population-level robustness estimate.
- Documented tests: 47 unit, 10 browser E2E, 6 Python math. Latest recorded baseline CI passed: https://github.com/Zephyrex21/vision-interpretability-studio/actions/runs/31878567583
- ONNX and TF.js weight files together total 89,426,914 bytes (89.4 MB decimal), excluding runtime assets. Already lazy-loaded; do not preload both.
- Training notebook: [repository copy](../ml/notebooks/vision_interpretability_phase1.ipynb); [original Kaggle notebook supplied by author](https://www.kaggle.com/code/saurabhrajshekhar/vision-interpretability-studio-onnx). Use repository copy initially; verify original artifacts only when needed. Avoid rerunning training just to establish a baseline.

## Architecture and scope

```
Image / sample / dataset
  -> shared preprocessing + image identity
  -> experiment controller (request ID, cancellation, cache)
  -> model registry / capability-based adapters
     -> ONNX: logits, CAM where GAP+linear applies, activation maps, occlusion
     -> TF.js: gradients, Grad-CAM++, Integrated Gradients, FGSM
  -> typed prediction / explanation / robustness result
  -> synchronized workbench + report export

Python reference + frozen dataset manifest
  -> reproducible evaluation runner -> versioned metrics and sample outputs
  -> regression fixtures + benchmark report
```

Introduce interfaces only when a second implementation needs them; do not abstract all existing components upfront. Separate true argmax prediction from explanation target. Normalize and record input transform, class mapping, model version, algorithm settings, runtime and latency. Never imply coarse CAM is pixel-exact causal attribution.

## Ordered backlog and exit gates

| Phase | Deliverables (in order) | Acceptance gate |
|---|---|---|
| 1 — Correctness | Match notebook evaluation geometry (resize shortest side to 182, center crop 160 with explicit rounding/interpolation); ensure overlays show the same model crop; document differences if browser interpolation cannot exactly match. Correct Grad-CAM/Grad-CAM++ wording/maths against references; separate target and prediction; guard stale async requests; retry failed session/weight loads; dispose tensors and object URLs; cancellable occlusion. | Regression fixtures for nonsquare inputs, target override, retries, async race and memory behavior; actual inference tests and all available baseline checks pass; no regressions to six tabs. |
| 2 — Scientific proof | Deterministic held-out subset (pilot 50–100, full target 500–1000 labeled examples if available); immutable split/seed and manifest; report accuracy, macro F1, confusion matrix, calibration (ECE/Brier), parity, explanation deletion/insertion AUC with consistent mask/baseline, random saliency baseline and stability; separate errors and OOD examples. Produce JSON + Markdown report. | Re-runnable CLI, pinned configuration, sample counts, hashes and limitations; no invented scores; compare methods for the same model, image and target; hold full runs until pilot valid. Validation used for checkpoint selection is explicitly not an independent test set. If no disjoint labeled test set exists, label results validation-only. |
| 3 — Model and explanation extensibility | Add minimal model adapter and capability flags only after Phase 1; one lightweight additional classifier (MobileNetV3 preferred, verify artifact, license, label space and preprocessing first); Integrated Gradients with completeness check, then SmoothGrad if resources allow; synchronized image and target; compare models only on shared label space or clearly label differing class sets. | Original model remains supported; new adapter produces actual inference; unsupported methods disabled with reasons; reference parity and explanation tests; report model provenance. |
| 4 — Robustness and runtime | FGSM epsilon sweep on owned/authorized test models; natural corruption curves; optional PGD only after pilot. Add latency/memory measurements, worker isolation where practical, model caching; evaluate quantization and hardware acceleration with measured parity/accuracy tradeoff; keep WASM fallback. | Record clean and perturbed accuracy and conditional attack success with denominators; measure cold/warm latency and artifact bytes on documented device; no unsupported performance claims. |
| 5 — Intelligent explanation engine | Plain-English decision summary, Explore/Research detail, identical-crop equal-area masking experiments, honest confidence-change and model comparison summaries. | Actual target scores, flat-map handling, no causal or semantic claims, numerical and browser regression tests. |
| 6 — Unified workbench | Shared image, target and experiment state; synchronized visualizations; history and report export. | Same input and target across supported tools, stale results invalidated, reproducible exports and accessible controls. |
| 7 — Multi-model intelligence | Add a verified compact CNN; compare shared labels, model size, accuracy, disagreement and attributions; retain pooled MLP as baseline. | Model provenance/license, preprocessing and parity documented; same-manifest comparison. |
| 8 — Counterfactual and reliability lab | Region selection/masking, corruption sweeps, prediction flips, evaluated uncertainty and distribution-shift indicators. | Real measured results and explicit limitations; no unsupported reliability claims. |
| 9 — Research dashboard | Independent test data if available, class metrics and calibration, explanation faithfulness and experiment reports. | Manifest, denominators and methods traceable; label validation-only when independence unavailable. |
| 10 — Premium experience | Refine analytical workspace, guided demos, responsive interactions, browser performance and accessibility. | Browser verification and real-device profiling; preserve working tools. |
| 11 — Release | Model cards, benchmark report, demo/case study, deployment smoke check and versioned release. | CI green, verified deployment and evidence-backed claims. |

## Measurement contracts

- Classification: top-1 accuracy, macro F1 and confusion matrix on labeled examples. Report split, sample count and model selection history.
- Parity: compare logits for identical preprocessed inputs (report max/mean error, top-1 agreement); initial target max absolute difference <= 1e-4 for the same float32 representation, investigate exceptions instead of suppressing them.
- Explanation: compare normalized maps on same spatial grid, same target and perturbation protocol. Report insertion AUC (higher better), deletion AUC (lower better), random baseline, and method-specific compute cost. Test all-zero maps, finite outputs, shape and repeatability. Do not equate heatmap agreement with causal validity.
- Robustness: clean and corrupted accuracy, prediction flip rate versus baseline, conditional attack success on initially correct images, epsilon/perturbation bounds and denominators.
- Runtime: cold load bytes and time; warm p50/p95; peak memory proxy and repeated-run tensor counts on a documented device/browser. Record baseline before proposing speedup thresholds.
- Release: regression-free six-tab workflow, no new unnecessary network calls; only measured claims in public documentation.

## Cost- and usage-aware execution

1. Work one scoped phase at a time, with Phase 1 correctness first. Keep the existing assets, lockfile and architecture; inspect only impacted files and immediate tests.
2. Review once, patch in coherent batches, run targeted tests/typechecks first, then full CI once per meaningful batch. Do not install heavyweight Python/GPU stacks for frontend fixes.
3. Use short deterministic fixtures and a small pilot before full dataset evaluation; use Kaggle only when GPU/model artifact generation is necessary. No paid APIs, repeated unnecessary retraining or automated dependency churn.
4. Prefer minimal reusable fixes over duplicate implementations; preserve working behavior. Do not add speculative features, superficial badges, or unrelated refactors.
5. Report changed paths, actual test results, blockers, and next phase in a compact handoff. Mark unrun checks explicitly; never claim tests passed without evidence.
6. Use separate reviewable commits per phase, do not force-push, and only deploy production once verified.

## Explicitly deferred

Vision Transformers, arbitrary model upload, heavyweight dataset hosting, authentication/cloud sync, paid backend/GPU, live feature synthesis, and broad UI redesign. Reconsider only after correctness, evaluation and a viable second model. Avoid an LLM chatbot: it does not improve the core evidence.

## UI/UX priority adjustment

The author requested the visual overhaul before correctness work. The initial UI pass is scoped to presentation, responsive navigation, a precomputed sample preview and performance-friendly decorative surfaces. Shared experiment state and export remain planned; all ML correctness and evaluation gates still apply.

## Phase 1 — implementation and verification

Implemented shared training-aligned resize/crop geometry (182 shortest side, 160 center crop) across both browser engines and overlays; avoid re-cropping occlusion patches. Browser interpolation is not guaranteed identical to PIL. Separate actual prediction from explanation target; compare live maps for the same target. Stabilized Grad-CAM++ for the existing GAP/linear head, clarified scientific claims, made model loading retryable, cleaned up tensors/object URLs, ignored stale requests and canceled remaining occlusion passes after supersession.

Local real-model smoke test (Node 24, ONNX WASM and TF.js CPU, identical constant 0.5 input, 160×160): 10 finite logits, max absolute difference 2.3842e-6, TF.js tensor count 45 before/after disposed inference output. This is a single synthetic-input check, not full benchmark parity. Browser E2E and dataset-level preprocessing/accuracy validation remain external gates. The model assets, dependencies and UI layout are unchanged.

## Phase 2 — reproducible validation evidence

Implemented an offline WASM evaluation runner, exact image/model hashes and manifest replay, classification/calibration metrics, and attribution deletion/insertion curves against a seeded random baseline. The balanced 500-image validation sample yielded 96.0% accuracy, macro F1 0.9600 and ECE 0.0202. On 30 images, Grad-CAM and Grad-CAM++ outperform random patch ordering on both AUC metrics. Five identical preprocessed inputs gave ONNX/TF.js maximum logit error 7.63e-6, 100% top-1 agreement, and unchanged tensor count. See [protocol and results](../ml/evaluation/README.md).

Limitations: validation is not held out from checkpoint selection; the difference from the notebook's reported 88.2% is not yet reconciled. Independent test/OOD data and broader parity/browser measurements remain open. No retraining or additional model weights were introduced.

## Phase 3 — model and explanation extensibility

A lazy-loaded Model Lab compares original ResNet-18 and a newly trained compact Pooled MLP on the same ten labels and crop. The baseline uses 5,000 training images and 320 pooled RGB/edge features with a 32-unit ReLU hidden layer. On the same 500-image validation manifest, it reaches 49.6% accuracy and macro F1 0.4918 (not an independent test). The training optimizer reached its 100-iteration limit. See [model card](../ml/baseline/README.md).

The capability registry guards unsupported methods. ResNet-18 supports live Integrated Gradients with a neutral gray baseline, signed logit completeness, cancellable trapezoidal integration and magnitude overlays. Existing six tabs remain unchanged. The new baseline is deliberately small and internally trained rather than a pretrained MobileNetV3; SmoothGrad and an independent second CNN are deferred. Full browser and dataset-level IG validation remain open.

## Phase 4 — robustness and runtime

Completed custom natural-corruption pilot on 50 balanced validation images (clean 96%, radius-3 blur 20%); real FGSM epsilon sweep on ten balanced images (ten initially correct, eight flips at 0.03; all pixel budgets verified). Exact reports, local WASM p50/p95, sampled process RSS and model hashes are in [robustness](../ml/robustness/README.md). The browser playground reuses the original image gradient across epsilon changes, retaining only CPU arrays in a weak-key cache. The FGSM run retained 44 tensors before/after. The Adversarial workbench exposes the measured summaries and links to the underlying protocol.

These are small validation pilots, not independent test data. Browser end-to-end timing/memory and actual speedup have not been measured. Quantization, hardware acceleration and workers are deferred pending browser profiling; WASM fallback and original weights are unchanged.

## Phase 5 — intelligent decision evidence

The default Grad-CAM view now explains top and runner-up scores, confidence margin, the actual prediction vs alternate target, and original/heatmap view. Explore and Research modes keep the plain-language interpretation separate from exact mask indices and signed score changes. A user-triggered two-pass WASM test masks disjoint top/bottom 20% regions on the identical prepared input, retains the original target even if the top prediction flips, handles flat maps and reports contradictory or inconclusive results. Model Lab explains both models’ scores on the common target.

A three-demo offline PIL/WASM pilot using actual TypeScript ranking and comparison helpers is in [decision evidence](../ml/decision_evidence/README.md). Springer's target score dropped from 82.39% to 0.22% on the highlighted mask. The parachute result showed little change. These are illustrative and not independent validation. The local Chromium executable could not launch; a browser E2E spec is committed for CI. No LLM, retraining, additional model download or paid service was added.

## Phase 6 — unified experiment workspace

All live tools use a shared image identity; class override is synchronized across Grad-CAM, Model Lab and live Grad-CAM/Grad-CAM++ comparison. Layers, occlusion and FGSM preserve their native prediction/feature semantics. Fixed galleries are explicitly independent. Image changes invalidate in-flight visualizations, and the provider rejects stale image completions. Uploaded object URLs are owned by the session, not individual tools.

The last 50 completed runs are retained in memory and exportable as versioned JSON or Markdown, including class labels, model artifact hashes, preprocessing settings and recorded outputs. Local filenames are included; image bytes are excluded, so uploaded inputs must be supplied again for reproduction. No extra model, backend, dependency or persistent storage was introduced.

Local verification: 77 web unit tests, TypeScript/Vite build and lint passed. The browser E2E regression for shared sample/target and JSON download is committed; CI must verify browser behavior. The pre-existing large lazy-loaded bundle warning remains. No performance measurements or new accuracy claims were made.

## Phase 7 — multi-model intelligence

Trained a new 13,858-parameter, three-convolution-layer CNN with global pooling and a linear classifier, from the original Imagenette training split (same 5,000 images as Pooled MLP). The CPU-only NumPy artifact is 130,104 bytes and has live JavaScript inference and class-specific 5×5 CAM; only compatible methods appear enabled. Model Lab shows common-manifest accuracy, macro F1, artifact size, warm host timings and per-image predictions/scores/elapsed time. Reports include the new model hash.

On 500 manifest-verified validation images: CNN 57.2%, MLP 49.6%, ResNet-18 96.0% (ResNet metrics replay the existing frozen report). The JS CNN agreed with Python on 500/500 predictions; five-example max logit error 1.41e-6. A 30-image warm host profile measured p50 1.59 ms CNN, 0.46 ms MLP, 84.53 ms ResNet ONNX; actual runtime measurements are not browser latencies. Agreement counts, reproducible training and measured limitations are in [model card](../ml/compact_cnn/README.md).

The compact model is a practical accuracy/size trade-off, not a replacement for ResNet or an independent test result. An 18-epoch pilot preceded the fixed 40-epoch training run; independent test data remains deferred. Local verification: 79 web unit tests, build and lint. Phase 7 browser E2E is committed for CI. No new dependencies or backend.

## Phase 8 — counterfactual and reliability lab

Added an eighth workbench tab, **What if?**, linked from the prediction decision guide. Users choose a region directly on the model crop or start from CAM-ranked regions, then hide cells, darken, blur or pixelate. Three independent levels, actual before/after predictions, fixed-target score changes, uncertainty signals and session export are supported. Image changes and cancellation invalidate previous trials. The original crop is never resized again.

On a frozen 500-image clean validation report, entropy error-ranking AUROC was 0.9390; 7/439 predictions above the 90% threshold were incorrect. The exact browser pixel transforms were replayed in Node on a balanced 20-image pilot (200 real ONNX forwards). Strong blur reduced accuracy to 30% with 82.1% mean top score, including 4/8 incorrect high-score predictions. See [protocol](../ml/reliability/README.md). This is exploratory validation and label-preservation is assumed; no true OOD detector or independent test claim is made.

Phase 7 CI had a browser assertion failure on an actually disabled native option; the regression now checks the disabled attribute directly. Phase 8 includes new numerical and browser regression checks. The new feature adds no model assets or dependencies.

## Phase 9 — research dashboard

The lazy Research workspace consolidates all committed validation evidence into five sections. Model-specific confusion matrices, precision/recall/F1, ten-bin calibration, Brier/NLL, recorded ResNet error cases, insertion/deletion response and random baseline, paired model agreement, natural corruptions / exact live transforms / FGSM, uncertainty and source hashes are visible. Export JSON contains the full compact snapshot. No live experiment or model download is required for reading research.

A deterministic standard-library generator verifies source manifest and artifact hashes, sample identities and metric consistency; the CI Python test checks for stale snapshots. The dashboard explicitly distinguishes notebook-reported 88.2% from 96.0% on the later balanced validation sample; independent test and genuine OOD evaluation are still unavailable. This phase organizes existing measured evidence rather than rerunning expensive benchmarks. The Phase 8 CI run passed all three jobs (web build/test, Python math, browser E2E).

## Phase 10 — premium experience

Grouped navigation (explanations, prediction tests, comparison/research), a responsive sidebar, three curated sample journeys, URL-synchronized tool selection, reduced-motion support, and keyboard focus containment/return in onboarding. Shared image and target are not serialized into URLs, preserving session privacy. No dependency or new model assets were added.

Measured on two production builds with the same dependency lockfile, static JS/CSS gzip-9 sizes dropped from 206.4 to 133.3 KiB on Home and 219.3 to 148.3 KiB on Research; Grad-CAM changed from 216.6 to 217.7 KiB. Removing manual ONNX chunk grouping prevents shared utilities from pulling the inference engine into these reading routes. A manifest-based report and CI budgets (150 KiB Home, 165 KiB Research) guard against regression. This is not a Lighthouse score, browser latency measurement, or physical-device check.

Phase 9 CI revealed two E2E locator failures (ambiguous Research buttons and an implicit model-select label). Both have been corrected; Phase 10 adds mobile navigation/history coverage and guided example/focus unit tests. Phase 10 CI subsequently passed all three jobs, including browser E2E.

## Phase 11 — release candidate

Unified model cards, a measured engineering case study, a guided demonstration, source-level candidate version 1.0.0-rc.1, changelog, release checklist and manual production smoke workflow. The smoke journey verifies the Research dashboard without classifier downloads, the live Grad-CAM result, sample changes and model session reuse. Phase 10's CI and production deployment passed; the live production check verified Research model switching and a genuine chain-saw inference.

The Phase 11 candidate passed [all three CI jobs](https://github.com/Zephyrex21/vision-interpretability-studio/actions/runs/52337273017) (87 web, 18 Python, 16 browser tests; one intentional desktop skip), and Vercel production served the exact candidate commit as READY. Remaining deployed-site smoke, physical-device, independent-user and independent-test work is tracked in the [release checklist](RELEASE_CHECKLIST.md). No GitHub tag, independent accuracy claim, recorded demo video or stable release is implied.

## Phases 12–18 — Intelligence Lab

| Phase | Implementation | Remaining evidence / scope |
|---|---|---|
| 12 Scientific validation | Deterministic stratified bootstrap, class Wilson intervals, calibration-only threshold selection and disjoint evaluation; externally supplied prediction reports supported | Independent test provenance and training deduplication |
| 13 Universal models | Local ONNX import with strict input/output contract, label mapping, artifact SHA-256 | Arbitrary architectures, gradients or multi-input models not supported |
| 14 Automated auditor | Fixed-target attribution masks, brightness intervention, uncertainty and three-model comparison; sample batch runs | Interpret findings as diagnostics, not causal proof |
| 15 OOD intelligence | Synthetic input probes and entropy/confidence abstention | Natural OOD data, AUROC and operating-point validation |
| 16 Feature intelligence | Real pooled 512-D activations, PCA and nearest references | Larger labeled embedding corpus |
| 17 Runtime acceleration | Warm WASM profiling; opt-in WebGPU and isolated WASM-worker parity/latency | Physical device profiling and quantization |
| 18 Experiment management | Opt-in local audit archive, comparisons, removal and JSON export | No cloud persistence or multi-user collaboration |

See [Intelligence Lab protocol](INTELLIGENCE_LAB.md) for precise scope and reproduction instructions.

## Research evidence extension

Actual inference on 300 external UCI handwritten-digit inputs; two-sample OOD AUROC and threshold rejection, paired attribution bootstrap/sign tests with multiplicity correction, and calibration-only temperature fitting. Raw predictions, data/model hashes, deterministic CI gate, documentation and interactive summaries are shipped. Independent in-domain and natural-image near-OOD benchmarks remain outstanding. See [research evidence](RESEARCH_EVIDENCE.md).
