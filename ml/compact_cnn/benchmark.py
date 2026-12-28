"""Prepare exact validation RGBA inputs and run local Node/JS/WASM measurements."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"ml/evaluation"))
from evaluate import preprocess, sha256, classification_metrics  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", required=True, type=Path)
    args = p.parse_args()
    manifest_path = ROOT/"ml/evaluation/results/imagenette-val-500.json"
    manifest = json.loads(manifest_path.read_text())
    records = manifest["records"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        with (path/"crops.rgba").open("wb") as f:
            for r in records:
                source = args.val/r["path"]
                if sha256(source) != r["sha256"]:
                    raise ValueError("Validation manifest mismatch")
                rgb = np.rint(preprocess(source).transpose(1, 2, 0)*255).astype(np.uint8)
                rgba = np.concatenate([rgb, np.full((160, 160, 1), 255, np.uint8)], axis=2)
                f.write(rgba.tobytes())
        subprocess.run(["node", str(ROOT/"apps/web/scripts/compact-benchmark.mjs"), str(path)], check=True)
        report = json.loads((path/"result.json").read_text())
    compact = json.loads((ROOT/"ml/compact_cnn/results.json").read_text())
    if compact["validation_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Training report manifest mismatch")
    expected = np.array(compact["predicted_indices"])
    actual = np.argmax(report["cnn_logits"], axis=1)
    errors = np.abs(np.asarray(report["cnn_logits"][:5])-np.asarray([p["logits"] for p in compact["parity"]]))
    parity = {"count": len(actual), "top1_agreement": float((actual == expected).mean()), "max_logit_error_first_five": float(errors.max())}
    if parity["top1_agreement"] != 1 or parity["max_logit_error_first_five"] > 1e-4:
        raise ValueError(f"CNN Python/JS parity failed: {parity}")
    label = np.array([r["label"] for r in records])
    def probabilities(logits):
        x = np.array(logits)
        e = np.exp(x-x.max(axis=1, keepdims=True))
        return e/e.sum(axis=1, keepdims=True)
    pooled = np.argmax(report["pooled_logits"], axis=1)
    resnet = np.array([r["prediction"] for r in records])
    models = {"resnet18": resnet, "compact-cnn": actual, "pooled-mlp": pooled}
    pairwise = {}
    for i, (a, pa) in enumerate(models.items()):
        for b, pb in list(models.items())[i+1:]:
            pairwise[f"{a} / {b}"] = {"agreement_count": int((pa == pb).sum()), "disagreement_count": int((pa != pb).sum()), "count": len(label)}
    report["classification"] = {
        "resnet18": classification_metrics(label, np.array([r["probabilities"] for r in records])),
        "compact-cnn": classification_metrics(label, probabilities(report.pop("cnn_logits"))),
        "pooled-mlp": classification_metrics(label, probabilities(report.pop("pooled_logits"))),
    }
    report["pairwise"] = pairwise
    report["cnn_parity"] = parity
    report["resnet_timing_subset_top1_agreement"] = float(np.mean([r["prediction"] == records[r["index"]]["prediction"] for r in report.pop("resnet_subset")]))
    report["validation_count"] = len(label)
    report["validation_manifest_sha256"] = sha256(manifest_path)
    report["limitations"] = "ResNet full metrics replay shipped Phase 2 predictions; actual ONNX inference retested on 30 timing samples. CNN and MLP JS re-evaluated on all 500 exact PIL crops. Timing is warm local Node CPU/WASM, excludes image decode and weight load, includes conversion and forward pass. Not independent test or browser timings."
    (ROOT/"ml/compact_cnn/benchmark.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")
    print("CNN parity:", parity, "accuracy:", {k:v["accuracy"] for k,v in report["classification"].items()}, "runtime:", report["runtime"], flush=True)


if __name__ == "__main__":
    main()
