# Live demo — 2–3 minutes

No account, paid inference API, or backend is required. Use the [live studio](https://vision-interpretability-studio.vercel.app/). The first live inference may take several seconds to download the model and WASM runtime; open the studio beforehand or explain the loading state. Use built-in samples to avoid sharing private photos.

| Time | Action | What to explain |
| --- | --- | --- |
| 0:00–0:25 | Open [Grad-CAM](https://vision-interpretability-studio.vercel.app/app?tab=gradcam), choose a sample, inspect the prediction and switch to the heatmap. | Real on-device inference, model probabilities, coarse attribution; the heatmap is not causal proof. |
| 0:25–0:55 | Select **English springer**, then **Test highlighted regions**. Compare equal-area highlighted and low-activation masks. | The chosen target stays fixed. An actual score change is more informative than a visually appealing heatmap alone. |
| 0:55–1:20 | Open [What if?](https://vision-interpretability-studio.vercel.app/app?tab=what-if), select a region or a blur intervention, run the trial. | Predictions and uncertainty may change despite the image retaining its meaning for a person. |
| 1:20–1:50 | Open [Model Lab](https://vision-interpretability-studio.vercel.app/app?tab=model-lab), run comparison on the shared sample. | Three models share one label space; size, latency and accuracy trade off. The MLP cannot produce a valid CAM and unsupported methods are disabled. |
| 1:50–2:20 | Open [Research](https://vision-interpretability-studio.vercel.app/app?tab=research), switch Classification model and inspect matrix cells; show Evidence and export. | 500 validation examples, manifest, calibration, attribution baselines, and robustness protocols. No independent test claim. |

## Technical interview follow-up

Explain forward-only CAM for the GAP/linear architecture, the separate gradient-capable TF.js port, lazy engine loading, and how image changes invalidate stale experiments. Distinguish the 88.2% notebook result from 96% on a later validation-only protocol. For a reliable offline reference, use the committed reports rather than promising specific live per-image scores.

## Portfolio summary

Built a privacy-first vision interpretability workbench with nine workflows and three trained classifiers. Implemented browser-native inference, model attribution, equal-area masking, robustness and calibration analysis, and reproducible experiment exports. Evaluated on 500 balanced validation examples and compared saliency methods against seeded random masking; improved static homepage bundle size by 35.4%.

This is a scripted demonstration, not a recorded video or independent user study.
