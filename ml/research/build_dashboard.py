"""Build a compact, hash-checked research dashboard from committed evidence; no inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "apps/web/src/data/researchDashboard.json"
SOURCES = {
    "validation": "ml/evaluation/results/imagenette-val-500.json",
    "parity": "ml/evaluation/results/imagenette-parity-5.json",
    "models": "ml/compact_cnn/benchmark.json",
    "corruptions": "ml/robustness/corruptions.json",
    "fgsm": "ml/robustness/fgsm.json",
    "runtime": "ml/robustness/runtime.json",
    "reliability": "ml/reliability/results.json",
    "decision": "ml/decision_evidence/pilot.json",
}
MODEL_FILES = {
    "resnet18": ("ResNet-18", "model_gradcam.onnx"),
    "compact-cnn": ("Compact CNN", "compact-cnn.json"),
    "pooled-mlp": ("Pooled MLP", "pooled-mlp.json"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_classification(metrics, count, classes):
    matrix = metrics["confusion_matrix"]
    require(len(matrix) == classes and all(len(row) == classes for row in matrix), "Invalid matrix dimensions")
    require(all(isinstance(v, int) and v >= 0 for row in matrix for v in row), "Invalid confusion count")
    require(sum(map(sum, matrix)) == count, "Confusion count mismatch")
    require(len(metrics["per_class"]) == classes, "Missing per-class data")
    require([sum(row) for row in matrix] == [c["support"] for c in metrics["per_class"]], "Class supports differ")
    require(math.isclose(sum(matrix[i][i] for i in range(classes))/count, metrics["accuracy"], abs_tol=1e-9), "Accuracy mismatch")
    bins = metrics["calibration_bins"]
    require(len(bins) == 10 and sum(b["count"] for b in bins) == count, "Calibration count mismatch")
    require(all((b["count"] == 0 and b["accuracy"] is None and b["confidence"] is None) or
                (b["count"] > 0 and 0 <= b["accuracy"] <= 1 and 0 <= b["confidence"] <= 1) for b in bins), "Invalid calibration bin")
    require(math.isclose(sum(b["count"]*abs(b["confidence"]-b["accuracy"]) for b in bins if b["count"])/count,
                         metrics["ece_10_bins"], abs_tol=1e-9), "ECE mismatch")


def build():
    src = {key: json.loads((ROOT/path).read_text()) for key, path in SOURCES.items()}
    hashes = {key: digest(ROOT/path) for key, path in SOURCES.items()}
    v, models, rel = src["validation"], src["models"], src["reliability"]
    labels = v["model"]["labels"]
    count = v["dataset"]["count"]
    require(labels == json.loads((ROOT/"apps/web/src/data/classLabels.json").read_text()), "Label order mismatch")
    require(count == len(v["records"]) == models["validation_count"] == rel["clean_500"]["count"], "Validation counts differ")
    require(models["validation_manifest_sha256"] == rel["manifest_sha256"] == hashes["validation"], "Manifest hash mismatch")
    model_sha = v["model"]["sha256"]
    require(model_sha == rel["model_sha256"] == src["runtime"]["model_sha256"] == src["decision"]["model_sha256"] ==
            src["corruptions"]["runtime"]["model_sha256"], "ResNet source artifact mismatch")
    require(models["classification"]["resnet18"] == v["classification"], "ResNet results mismatch")
    index = {r["path"]: r for r in v["records"]}
    for key in ("corruptions", "fgsm", "reliability"):
        records = src[key]["records"]
        require(all(r["path"] in index and r["sha256"] == index[r["path"]]["sha256"] and
                    r["label"] == index[r["path"]]["label"] for r in records), f"{key} sample mismatch")
    model_rows = {}
    for mid, (name, file) in MODEL_FILES.items():
        m, artifact = models["classification"][mid], models["artifact"][file]
        validate_classification(m, count, len(labels))
        path = ROOT/"apps/web/public/models"/file
        require(digest(path) == artifact["sha256"] and path.stat().st_size == artifact["bytes"], f"{mid} artifact mismatch")
        model_rows[mid] = {"name": name, "file": file, "artifact": artifact, "runtime": models["runtime"][mid], "classification": m}
    errors = sorted([{"path": r["path"], "true": r["label"], "predicted": r["prediction"], "confidence": r["confidence"]}
                     for r in v["records"] if r["label"] != r["prediction"]], key=lambda r: -r["confidence"])
    require(len(errors) == rel["clean_500"]["errors"], "Error report mismatch")
    faith = v["faithfulness"]["methods"]
    pilot = [{"file": r["file"], "target": r["observations"]["target"], "original": r["observations"]["original"]["score"],
              "high": r["observations"]["high"]["score"], "low": r["observations"]["low"]["score"]} for r in src["decision"]["records"]]
    corrupt = [{k:c[k] for k in ("kind","severity","n","correct","accuracy","prediction_flips","initially_correct","initially_correct_now_wrong")} for c in src["corruptions"]["conditions"]]
    shifts = [{"mode":c["mode"],"strength":c["strength"],"label":c["label"],"metrics":c["metrics"]} for c in rel["conditions"]]
    return {
        "schemaVersion": 1, "dataset": v["dataset"], "labels": labels, "preprocess": v["protocol"]["preprocess"],
        "models": model_rows, "pairwise": models["pairwise"], "errors": errors,
        "faithfulness": {"count": len(v["faithfulness"]["records"]), "fractions": v["protocol"]["fractions"], "methods": faith,
                         "protocol": "Same predicted class, 5×5 grid, gray baseline 0.5, five steps; horizontal flip similarity after realignment.",
                         "decisionPilot": pilot},
        "robustness": {"natural": corrupt, "fgsm": src["fgsm"]["conditions"], "shift": shifts, "uncertainty": rel["clean_500"]},
        "parity": {k:src["parity"][k] for k in ("count","max_absolute_logit_error","mean_absolute_logit_error","top1_agreement","tensors_before","tensors_after")},
        "cnnParity": models["cnn_parity"], "environment": models["environment"], "timingLimitations": models["limitations"],
        "sources": [{"key": key, "path": path, "sha256": hashes[key]} for key,path in SOURCES.items()],
        "limitations": v["limitations"] + ["Natural and custom corruption pilots are not standard ImageNet-C or a certified robustness result.",
            "FGSM, region masking, and faithfulness measurements use different small subsets and protocols.",
            "Compact CNN and pooled MLP have different training capacity; accuracy is not general-purpose recognition.",
            "Runtime metrics are warm local Node CPU/WASM, not measured browser performance."]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the committed dashboard differs semantically from source reports.")
    args = parser.parse_args()
    data = build()
    if args.check:
        require(json.loads(OUTPUT.read_text()) == data, "Research dashboard stale; regenerate it")
        print("Research dashboard source hashes and values verified")
    else:
        OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
        print("Generated", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
