# Imagenette evaluation

**Split:** Imagenette validation (checkpoint selection) · **Images:** 500 · **Seed:** 42

This is validation evidence, not an independent test-set result.

| Classification metric | Result |
| --- | ---: |
| Accuracy | 96.00% |
| Macro F1 | 0.9600 |
| Macro recall | 0.9600 |
| ECE (10 bins; lower better) | 0.0202 |
| Multiclass Brier (lower better) | 0.0647 |
| Negative log-likelihood | 0.1461 |

## Per-class results

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| tench | 50 | 1.000 | 0.960 | 0.980 |
| English springer | 50 | 0.962 | 1.000 | 0.980 |
| cassette player | 50 | 0.942 | 0.980 | 0.961 |
| chain saw | 50 | 0.958 | 0.920 | 0.939 |
| church | 50 | 1.000 | 0.920 | 0.958 |
| French horn | 50 | 0.942 | 0.980 | 0.961 |
| garbage truck | 50 | 0.961 | 0.980 | 0.970 |
| gas pump | 50 | 0.923 | 0.960 | 0.941 |
| golf ball | 50 | 0.940 | 0.940 | 0.940 |
| parachute | 50 | 0.980 | 0.960 | 0.970 |

## Explanation evaluation (30 images)

Original predicted class; 5×5 gray patch baseline. Insertion: higher is better. Deletion: lower is better.

| Method | Insertion AUC ↑ | Deletion AUC ↓ | Flip-aligned similarity ↑ |
| --- | ---: | ---: | ---: |
| gradcam | 0.7270 | 0.3761 | 0.8503 |
| gradcam_plus_plus | 0.7231 | 0.3931 | 0.8450 |
| random | 0.5643 | 0.5343 | — |

The JSON report contains the confusion matrix, calibration bins, exact image hashes, predictions and per-image attribution curves.

## Limitations

- Validation was used to select the checkpoint; no independent test-set claim.
- Balanced sampling is not naturally weighted full-split accuracy.
- Explanation metrics are specific to the gray-mask protocol and coarse map resolution.
- PIL evaluation and browser canvas interpolation may differ.
- No OOD dataset evaluated.
