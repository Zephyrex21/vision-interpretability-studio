# Intelligence Lab

The studio's tenth workflow is a browser-native research and diagnostics lab. It does not use an LLM, backend, image upload service or new pretrained weights.

## Scientific validation

The frozen 500-image balanced validation report contains 480 correct ResNet-18 predictions (96%). A deterministic 2,000-replicate within-class bootstrap gives a 95% percentile interval of 94.4–97.6%; per-class intervals use Wilson's method. Stratified calibration and evaluation subsets contain 250 records each. The confidence threshold is chosen on calibration only from seven candidates, targeting at least 98% accepted accuracy and 20 accepted records. The selected 0.70 threshold accepts 240 of 250 evaluation records, of which 233 are correct (97.08% conditional accuracy; 96% coverage). These subsets are not independent of checkpoint selection. Confidence is not a probability of correctness or an OOD guarantee.

Reproduce from the repository root:

```sh
python ml/scientific/validate.py --check
python ml/scientific/validate.py --report /path/to/predictions.json --output /tmp/external-validation.json
````
An external prediction report must follow the frozen evaluation schema, match the model hash and label order, and provide distinct image byte hashes. Overlap is checked against the reference report only; true independence also requires externally documented dataset provenance and checks against training data and near-duplicates. External reports must use a separate output path and cannot overwrite the shipped report by default.

## Live tools

- **Audit:** analyzes a fixed target across clean input, equal-area high/low attribution masking and 50% brightness intervention, with predictions from all three built-in classifiers. A changed score is an intervention response, not proof of a causal explanation. Batch mode uses the bundled sample gallery.
- **Unfamiliar inputs:** deterministic uniform gray, checkerboard and RGB noise expose overconfidence on synthetic patterns. Neither observed probes nor the abstention threshold measure natural OOD AUROC.
- **Feature space:** actual spatially pooled final 512-channel ResNet-18 activations for the current image and ten bundled references; deterministic PCA and Euclidean nearest neighbors in the original space. Small-gallery exploration, not a dataset-wide clustering claim.
- **Import model:** one local ONNX file up to 64 MiB, one float32 NCHW RGB input, square 32–512 pixels, one float32 [1, classes] logits output, supplied unique class labels, RGB [0,1] pixels. Models needing different preprocessing must include it in their graph. WASM compatibility only; native custom operations, multi-input and non-classification models are out of scope. SHA-256 identifies the artifact; not a security certification.
- **Runtime:** identical crop; one warmup and five measured logits-only passes per provider. WASM baseline, optional WebGPU and isolated WASM worker; p50/p95, session wait/init and top-1/logit parity. Optional provider fallback can occur, no speedup or memory claim. No quantized artifact is included.
- **Archive:** opt-in browser-local audit records (up to 30), named comparisons and JSON export. Stores filenames and numeric results, not source images or data URLs. Clear records when using a shared device. No cloud sync.

## Verification

Run web lint, typecheck, unit tests, the production build and browser E2E through the repository CI. The fixture ONNX model uses ReduceMean to exercise the import contract without pretending to be a trained classifier. Independent test/real OOD data, cross-device runtime evaluation and quantization are separate evidence gates, not claimed complete.

## Research evidence extension

The Validation and Unfamiliar inputs sections now display real external handwritten-digit far-OOD results, paired attribution statistics and calibration-only temperature fitting. See the [research evidence report](RESEARCH_EVIDENCE.md) for configuration, numerical results, raw provenance and boundaries. Digit inputs are real but not natural-image near-OOD; independent in-domain testing is still outstanding.
