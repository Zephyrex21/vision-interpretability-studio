# Research evidence — reproducibility and limitations

**Model:** shipped ResNet-18 ONNX artifact, SHA-256 `adfef63498edaaa6b263aabcf647b5139dac1d0be25aaeaa38f9580f6ec09963`. No retraining, external API, or change to inference scores. This is a reproducible engineering evaluation, not a peer-reviewed publication.

## 1. External far-out-of-distribution benchmark

Source: Alpaydin, E. & Kaynak, C. (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, CC BY 4.0. The scikit-learn bundled test subset contains 1,797 handwritten digit records. The benchmark uses a seeded, balanced selection of 300 (30 per digit), with actual WASM inference on the frozen model. Grayscale bitmaps are scaled to 8-bit intensities, converted to RGB, resized to 182×182, and center-cropped to 160×160. Each source-row identity and all ten output probabilities are recorded.

| OOD-positive ranking statistic | AUROC | 95% bootstrap interval |
| --- | ---: | ---: |
| One minus maximum softmax score | 0.9540 | 0.9389–0.9675 |
| Normalized predictive entropy | 0.9588 | 0.9450–0.9708 |

Comparison population: 500 frozen Imagenette validation records. Two-population, class-stratified bootstrap with 2,000 replicates. Intervals are pointwise, not adjusted for writer-level correlation. These metrics do not characterize near-OOD natural images, deployment prevalence or independent in-domain classification accuracy.

The existing 0.70 confidence threshold accepts **86/300 (28.7%, Wilson 95% 23.8–34.0%) of the digit inputs** despite there being no digit class. It accepts 472/500 (94.4%) of the reference validation records. This demonstrates the distinction between ranking unknown inputs and actually refusing them at a fixed operating point. No standalone OOD classifier is claimed.

## 2. Attribution evaluation against a random baseline

The existing 30 balanced validation examples supply paired insertion/deletion AUC differences. Each comparison uses the same input, target and perturbation grid. Positive benefit indicates higher insertion AUC or lower deletion AUC than the recorded seeded random ordering. Two-sided sign tests assess win balance, with Holm adjustment across four comparisons; 2,000 within-class bootstrap resamples estimate pointwise mean-benefit intervals.

| Explanation / metric | Mean paired benefit | 95% interval | Wins / 30 | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| Grad-CAM insertion | +0.1626 | 0.1052–0.2184 | 23 | 0.0157 |
| Grad-CAM deletion | +0.1582 | 0.1088–0.2126 | 25 | 0.0013 |
| Grad-CAM++ insertion | +0.1588 | 0.1023–0.2155 | 23 | 0.0157 |
| Grad-CAM++ deletion | +0.1412 | 0.0787–0.2079 | 23 | 0.0157 |

All four exploratory comparisons favor their explanation methods under the recorded protocol. This is not proof of causality or a prospective confirmatory study; selection, masking baseline, one random ranking per image and small sample size limit the inference.

## 3. Calibration-only temperature fitting

Grid search (0.50–5.00, step 0.05) minimizes NLL on the deterministic 250-record calibration subset. Evaluate only on the disjoint 250-record subset of the same checkpoint-selection validation data. Selected temperature = 1.10.

| Held-subset metric | Before | After |
| --- | ---: | ---: |
| Negative log likelihood | 0.15303 | 0.15093 |
| Multiclass Brier | 0.07161 | 0.07157 |
| 10-bin expected calibration error | 2.38% | 1.20% |
| Top-1 accuracy | 95.6% | 95.6% |

This is an exploratory calibration result and does not modify the deployed model, live confidence policy, or OOD benchmark. No statistically significant calibration improvement is asserted.

## 4. Reproduce

The [analysis protocol](../ml/scientific/PROTOCOL.md) fixes the experimental configuration. The raw [digit prediction manifest](../ml/scientific/ood-digits.json) includes model, dataset, source-row hashes, selection seed, probabilities and runtime versions. The generated [research evidence](../apps/web/src/data/researchEvidence.json) includes all statistics and source hashes.

From the repository root:

```sh
cd apps/web && npm ci && cd ../..
python -m pip install -r ml/evaluation/requirements.txt 'scikit-learn==1.8.0'
python ml/scientific/ood_digits.py --output /tmp/ood-digits-reproduction.json
python ml/scientific/research_evidence.py --check
python -m pytest ml/scientific/test_research_evidence.py
```

The `--check` command reproduces the summary from the committed raw prediction records, verifies the shipped model hash and rejects stale output. Fresh inference is opt-in; compare its per-row probabilities with the committed manifest using the same pinned environment listed in the raw report. Numerical differences across runtime/library versions are possible. CI does not rerun the 300 model forwards on every commit.

## 5. Outstanding scientific evidence

- Independent, labeled, in-domain evaluation with documented provenance and training-set/near-duplicate checks.
- Natural-image near-OOD benchmark with multiple separately documented datasets.
- Larger attribution evaluation with multiple random rankings, independent test images and sensitivity analysis of perturbation baselines.
- Prospective calibration and cross-device runtime verification.

No independent in-domain score, clinical/safety reliability, or state-of-the-art claim is supported.
