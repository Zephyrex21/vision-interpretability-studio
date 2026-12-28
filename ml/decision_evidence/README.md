# Decision evidence — Phase 5

The default Grad-CAM workbench explains the top prediction, runner-up, margin and chosen explanation target. Explore mode explains in plain English; Research mode also exposes the grid, signed percentage-point drops, chosen cell indices and mask protocol. The original crop/heatmap switch uses exactly the same prepared model input.

The on-demand region experiment uses the cached ResNet-18 WASM session and two additional forward passes. Sort the 25 raw CAM cells by normalized activation (stable row-major tie-breaking), independently mask the highest five and lowest five with gray RGB 127, and compare the original target score for the unmasked and two masked images. Both masks cover exactly 20% of the same crop. The target never changes on a prediction flip. Flat activation maps are not ranked. A 0.5 percentage-point display tolerance avoids overstating tiny observed differences. It is not a significance test.

## Offline evidence pilot

[Three bundled samples](pilot.json), actual shipped model and the TypeScript ranking and narrative comparison helpers; PIL preprocessing, not browser canvas. No new training or network inference.

| Sample | Original target score | High activation hidden | Low activation hidden |
| --- | ---: | ---: | ---: |
| Chain saw | 99.70% | 96.46% | 99.61% |
| Parachute | 100.00% (rounded) | 99.94% | 99.99% |
| English springer | 82.39% | 0.22% | 97.87% |

The springer sample changed its top prediction to chain saw after the high-activation mask; the parachute result was inconclusive under the display tolerance. These are illustrative demo samples, not an independent validation of explanation quality. The gray fill itself may introduce distribution shift; the test measures sensitivity to specific masks, not causal certainty.

Reproduce from the repo root with the existing web dependencies, Node 24 and the lightweight Python evaluation requirements:

```bash
python ml/decision_evidence/pilot.py
```

The Model Lab now gives a plain-English comparison of the two classifiers' decisions and scores for the same target. It does not infer which prediction is correct without a ground-truth label.
