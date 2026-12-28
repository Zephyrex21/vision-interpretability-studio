# Release verification checklist

Candidate: 1.0.0-rc.1

## Reproducible gates

- [ ] Run formatting, lint, type checks, 87+ unit tests, full browser suite and Python regressions on the candidate commit.
- [ ] Check `node scripts/bundle-report.mjs --check` after a production build.
- [ ] Confirm production alias is READY and points to the candidate commit.
- [ ] Run the manual **Production smoke** GitHub workflow after deployment (or `npm run test:production` from apps/web).
- [ ] Review homepage, Grad-CAM and Research on desktop and a physical mobile device; check dark/light, keyboard operation and reduced motion.
- [ ] Obtain independent test and user evidence before stronger research claims; no requirement to retrain for a UI release.

## Baseline verification, 28 Dec 2026

The preceding Phase 10 commit `05a433eda94694da28bf7edc000fe7c4980f60fd` passed [all three CI jobs](https://github.com/Zephyrex21/vision-interpretability-studio/actions/runs/52335436527). Vercel reported READY with the production alias pointing to that commit. A live desktop cloud-browser smoke run successfully switched Research to the Compact CNN confusion matrix (57.2% validation accuracy), then completed real Grad-CAM on the bundled chain-saw image (99.7% model probability). These observations apply to that commit, not a future deployment. No physical device or independent user testing was performed.

For installation-free demonstration, use the [demo guide](DEMO_GUIDE.md). Model facts and limitations are consolidated in the [model cards](MODEL_CARDS.md). The candidate is not a stable release or a published GitHub tag.
