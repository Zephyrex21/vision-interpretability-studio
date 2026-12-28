# Phase 4 — robustness and runtime

All pilots run locally on the shipped ResNet-18 model, using the existing WASM and TensorFlow.js engines without network inference. They are **validation evidence**, not independent test-set results.

## Natural image corruptions

50 deterministic, class-balanced images (five per class) drawn from the Phase 2 hashed 500-image manifest. Corruptions applied to the same preprocessed 160×160 crop. Gaussian noise is seeded per image; brightness multiplies pixels; blur uses PIL GaussianBlur. These are custom stress tests, **not** ImageNet-C scores.

| Condition | Accuracy |
| --- | ---: |
| Clean | 96% (48/50) |
| Brightness ×0.65 | 88% |
| Brightness ×0.35 | 64% |
| Gaussian noise σ=0.04 | 96% |
| Gaussian noise σ=0.10 | 90% |
| Gaussian blur radius=1 | 78% |
| Gaussian blur radius=3 | 20% |

[Full corruption report](corruptions.json) includes per-image predictions, hashes, flip rate and failure among initially correct inputs. Severe blur is the largest observed weakness under these specific settings.

## FGSM epsilon sweep

Ten balanced images drawn from the same 50-image pilot. One true-label cross-entropy gradient per clean input, reused across independent epsilon levels. All perturbations stayed within their L∞ budgets and [0,1] pixel bounds.

| Epsilon | Accuracy | Conditional attack success |
| --- | ---: | ---: |
| 0 | 100% (10/10) | 0% |
| 0.01 | 50% | 50% |
| 0.03 | 20% | 80% |
| 0.06 | 20% | 80% |

[FGSM report](fgsm.json) contains exact paths/hashes, per-image predictions, actual perturbation bounds and conditional denominators. ONNX/TF.js clean top-1 agreement was 10/10 and TF.js retained 44 tensors both before and after the sweep. Ten examples are an exploratory pilot, not a population-level robustness estimate.

## Runtime profile

[Runtime report](runtime.json): Node 24, single-thread ONNX WASM, Intel Xeon Platinum 8573C Linux host. One bundled crop, three warmups and 20 measured calls. Local initialization (including process creation/model loading) was 1.16 s, warm p50 92.2 ms and p95 148.0 ms, with maximum observed process RSS 277.5 MB (decimal). RSS is a sampled process-memory proxy, not a browser heap measurement or a true peak. Timings include local IPC/file I/O and shared-host scheduling; no browser or internet latency claim.

The browser FGSM playground now caches the clean image's classification and gradient-sign CPU arrays in a weak-key cache, reusing the same gradient for different epsilon values. It starts each attack from the original pixels and releases temporary tensors. No numerical speedup is claimed without a browser timing comparison.

## Reproduce

Install the existing app dependencies and the lightweight Python evaluation dependencies, then run from the repository root:

```bash
python ml/robustness/evaluate.py --dataset-root /path/to/imagenette2-160/val \
  --output /tmp/vision-corruptions.json --attack-dir /tmp/vision-attack
node apps/web/scripts/fgsm-sweep.mjs /tmp/vision-attack /tmp/vision-fgsm.json
python ml/robustness/profile.py --image apps/web/public/samples/sample_00_chain_saw.jpg \
  --output /tmp/vision-runtime.json
```

The dataset archive provenance and install instructions are in [evaluation](../evaluation/README.md). Seed, hashes and exact selection are recorded. Do not treat the exploratory pilot as a robust model certification.

To refresh the workbench summary after intentionally updating the committed reports, run `python ml/robustness/make_summary.py` and format the generated JSON using the app’s Prettier configuration.
