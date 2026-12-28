# Counterfactual and reliability lab

The **What if?** workbench runs real ResNet-18 inference on the same prepared 160×160 crop, with no second resize and no new inference engine. Select any of 25 equal-area cells (32×32 pixels), optionally start from high or low CAM regions, and test changes. The response tracks the same class across trials, before/after top prediction, signed score change, normalized entropy and top-two margin. Image pixels stay local; session exports contain settings and numeric results only.

## Changes and reproducibility

Each severity starts from the original crop. No chained transformations, new training, external API or statistical interpretation of the arbitrary severity steps is implied.

| Change | Mild | Medium | Strong |
| --- | --- | --- | --- |
| Region mask | 1/3 blend with 127 gray | 2/3 blend | Full 127 gray |
| Darkening | ×0.8 RGB | ×0.6 | ×0.4 |
| Box blur | Radius 1 | Radius 3 | Radius 5 |
| Pixelation | 4×4 block average | 8×8 | 16×16 |

Blur is a clipped-window RGB average, not Phase 4's PIL Gaussian blur. Values are rounded using Uint8ClampedArray; alpha is preserved. Browser interpolation and canvas handling of transparency may differ from the opaque PIL benchmark. Grad-CAM is used only to suggest selectable regions, not to prove causal importance. Masking may actually remove the labeled object, so no mask accuracy claim is made.

## Uncertainty evidence

Existing frozen 500-image validation predictions supply the clean evaluation. Normalized entropy is Shannon entropy divided by log(10); margin is top minus runner-up probability. Error-ranking AUROC estimates the probability that an incorrect prediction has a higher uncertainty score than a correct prediction (ties count half). It does not calibrate the probability of correctness.

| Statistic | Result |
| --- | ---: |
| Errors | 20/500 |
| Entropy error-ranking AUROC | 0.9390 |
| Low margin AUROC | 0.9401 |
| Low confidence AUROC | 0.9410 |
| Retained at top score ≥ 0.90 | 439/500 (87.8%) |
| Incorrect among retained | 7/439 (1.6%) |

A separate pilot uses the first two records from each of the ten classes in the frozen validation manifest (20 images, all initially correct). The exact TypeScript browser transform functions are executed on PIL-prepared opaque RGBA crops via Node, then classified with the shipped ONNX WASM model. Total 200 actual forwards: 20 clean plus 9 condition/strength combinations. File and model hashes, predictions, uncertainty, flip counts, and conditional initially-correct failures are in [results.json](results.json).

| Change | Mild | Medium | Strong |
| --- | ---: | ---: | ---: |
| Darkening | 18/20 | 18/20 | 18/20 |
| Blur | 19/20 | 12/20 | 6/20 |
| Pixelation | 9/20 | 6/20 | 8/20 |

Strong blur: 6/20 correct; mean top score 82.15%; 4/8 of the predictions with score ≥0.90 were incorrect. This shows **overconfident errors under these specific perturbations**; accuracy can be non-monotonic (see pixelation). This small validation stress test assumes labels remain valid despite corruption. It is not independent test evidence, a certified robustness estimate, or an evaluation on a true OOD dataset. Neither uncertainty score provides a reliable detector for out-of-distribution inputs.

## Re-run

From repository root with installed web dependencies, Python 3.11+ with the evaluation requirements and Node 22.18+:

```bash
python ml/reliability/evaluate.py --val /path/to/imagenette2-160/val
```

The script verifies each original image hash, runs the exact shared transforms and regenerates the raw report and web summary. Format the generated web JSON before committing. Unit tests cover grid boundaries, unchanged source pixels, levels, deterministic transform math and uncertainty validation; browser regression tests cover real prediction updates, sweep results and invalidation after image changes.
