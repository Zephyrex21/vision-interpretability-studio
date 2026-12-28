# Research dashboard — reproducible evidence index

The Research section of the app consolidates the project's **existing committed evaluations**. It is lazy-loaded, uses no inference engine, and does not download any model weights or dataset images. It is not a new benchmark or independent test.

## Included evidence

- **Overview:** common 500-image validation results, three artifact sizes, warm CPU/WASM timings, paired prediction agreements.
- **Classification:** selectable 10×10 confusion matrix with counts and row percentages, per-class precision/recall/F1, ten-bin calibration with sample counts, Brier score and NLL; the ResNet-18 misclassified-record filenames and top scores.
- **Explanations:** insertion and deletion AUC and sampled response curves for Grad-CAM, Grad-CAM++ and random ordering on 30 images, flip similarity and the three-image gray-mask pilot.
- **Robustness:** distinct 50-image natural-corruption, 20-image exact transform and 10-image FGSM protocols, flip counts and conditional denominators; uncertainty metrics and the confidence/accuracy gap under corruption.
- **Evidence:** exact report and artifact SHA-256 hashes, dataset/host/preprocessing details, ONNX/TF.js and CNN parity, limitations. Export JSON provides all displayed data, not image pixels.

The original notebook's reported 88.2% and the later frozen balanced sample's 96.0% are explicitly identified as different, unreconciled validation results. No independent held-out test or true OOD evaluation is claimed. The full reports contain the original per-image records; the web snapshot omits most per-image arrays for performance.

## Reproduce and verify

From the repository root:

```bash
python ml/research/build_dashboard.py
cd apps/web && npx prettier --write src/data/researchDashboard.json && cd ../..
python ml/research/build_dashboard.py --check
```

The generator verifies the common manifest fingerprint, sample identities, model artifact hashes and sizes, class order, confusion counts, calibration counts and ECE before emitting the compact snapshot. A Python regression in CI rejects stale data or inconsistent counts. Web unit and browser regression tests check model selection, matrix inspection, evidence switches and JSON export; browser regression checks that viewing the dashboard does not request classifier weights.

See the [original evaluation](../evaluation/README.md), [compact CNN benchmark](../compact_cnn/README.md), [robustness](../robustness/README.md), [decision evidence](../decision_evidence/README.md), and [reliability](../reliability/README.md) for the measurement protocols.
