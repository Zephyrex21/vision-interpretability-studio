# Release verification checklist

Candidate: 1.0.0-rc.1

## Reproducible gates

- [x] Formatting, lint, type checks, 87 web unit tests, 16 browser tests (one intentional desktop skip) and 18 Python regressions passed on the candidate commit.
- [x] Static route bundle budgets passed after a production build.
- [x] Vercel production alias confirmed READY with exact candidate commit.
- [ ] Run the manual **Production smoke** GitHub workflow after deployment (or `npm run test:production` from apps/web).
- [ ] Review homepage, Grad-CAM and Research on desktop and a physical mobile device; check dark/light, keyboard operation and reduced motion.
- [ ] Obtain independent test and user evidence before stronger research claims; no requirement to retrain for a UI release.

## Candidate verification, 29 Dec 2026 (IST)

Candidate commit `9492d4d3abeafcc85e9cfb4ea0aaed9120e8d99b` passed [all three CI jobs](https://github.com/Zephyrex21/vision-interpretability-studio/actions/runs/52337273017): 87 web unit tests, 18 Python tests, 16 browser tests, one intentional desktop skip of a touch-only assertion, no failures. Static compressed JS/CSS budgets passed (Home 133.3 KiB; Research 148.3 KiB). Vercel reported production READY at the exact candidate commit. The manual deployed-site smoke workflow remains unrun on this candidate; prior interactive checks are documented below.

## Baseline verification, 28 Dec 2026

The preceding Phase 10 commit `05a433eda94694da28bf7edc000fe7c4980f60fd` passed [all three CI jobs](https://github.com/Zephyrex21/vision-interpretability-studio/actions/runs/52335436527). Vercel reported READY with the production alias pointing to that commit. A live desktop cloud-browser smoke run successfully switched Research to the Compact CNN confusion matrix (57.2% validation accuracy), then completed real Grad-CAM on the bundled chain-saw image (99.7% model probability). These observations apply to that commit, not a future deployment. No physical device or independent user testing was performed.

For installation-free demonstration, use the [demo guide](DEMO_GUIDE.md). Model facts and limitations are consolidated in the [model cards](MODEL_CARDS.md). The candidate is not a stable release or a published GitHub tag.

## Intelligence Lab extension

- [ ] Verify the new commit's CI and deployed production SHA; prior candidate results do not carry forward automatically.
- [ ] Run Intel/Apple/mobile device profiling with WebGPU and isolated WASM worker where supported.
- [ ] Supply independent labeled test and natural OOD data, with training-set deduplication evidence.
- [ ] Validate a quantized artifact against the frozen classifier if quantization is pursued.
