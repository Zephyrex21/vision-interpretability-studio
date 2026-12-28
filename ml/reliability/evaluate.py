"""Validation error-ranking and exact browser corruption pilot, no network inference."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"ml/evaluation"))
from evaluate import preprocess, sha256  # noqa: E402


def error_auroc(scores, errors):
    """Probability a randomly chosen error ranks above a correct prediction (half ties)."""
    incorrect = scores[errors]
    correct = scores[~errors]
    if not len(incorrect) or not len(correct):
        return None
    delta = incorrect[:, None] - correct[None, :]
    return float(((delta > 0) + .5*(delta == 0)).mean())


def summarize(probabilities, labels):
    prob = np.asarray(probabilities, dtype=np.float64)
    predicted = prob.argmax(axis=1)
    errors = predicted != labels
    top = prob.max(axis=1)
    sorted_p = np.sort(prob, axis=1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    entropy = -(prob*np.log(np.maximum(prob, 1e-300))).sum(axis=1)/np.log(prob.shape[1])
    accepted = top >= .9
    return {"count": len(labels), "errors": int(errors.sum()),
            "accuracy": float((~errors).mean()), "mean_top_score": float(top.mean()),
            "mean_entropy": float(entropy.mean()),
            "entropyAuroc": error_auroc(entropy, errors),
            "lowMarginAuroc": error_auroc(1-margin, errors),
            "lowConfidenceAuroc": error_auroc(1-top, errors),
            "highScore": {"threshold": .9, "count": int(accepted.sum()), "errors": int((accepted & errors).sum())}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", required=True, type=Path)
    args = p.parse_args()
    manifest = ROOT/"ml/evaluation/results/imagenette-val-500.json"
    records = json.loads(manifest.read_text())["records"]
    clean = summarize([r["probabilities"] for r in records], np.array([r["label"] for r in records]))
    selected = []
    for k in range(10):
        selected.extend([r for r in records if r["label"] == k][:2])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        with (path/"crops.rgba").open("wb") as f:
            for r in selected:
                source = args.val/r["path"]
                if sha256(source) != r["sha256"]:
                    raise ValueError("Validation manifest mismatch")
                rgb = np.rint(preprocess(source).transpose(1,2,0)*255).astype(np.uint8)
                f.write(np.concatenate([rgb,np.full((160,160,1),255,np.uint8)],axis=2).tobytes())
        subprocess.run(["node", str(ROOT/"apps/web/scripts/reliability-benchmark.mjs"), str(path)],check=True)
        report = json.loads((path/"result.json").read_text())
    label = np.array([r["label"] for r in selected])
    original = np.array([r["prediction"] for r in report["conditions"][0]["predictions"]])
    initially_correct = original == label
    for condition in report["conditions"]:
        pred = np.array([r["prediction"] for r in condition["predictions"]])
        condition["metrics"] = summarize([r["probabilities"] for r in condition["predictions"]], label)
        condition["metrics"]["flips"] = int((pred != original).sum())
        condition["metrics"]["initially_correct"] = int(initially_correct.sum())
        condition["metrics"]["initially_correct_now_wrong"] = int((initially_correct & (pred != label)).sum())
    report.update({"schema":1,"manifest_sha256":sha256(manifest),
                   "model_sha256":sha256(ROOT/"apps/web/public/models/model_gradcam.onnx"),
                   "clean_500":clean,"records":[{k:r[k] for k in ("path","label","sha256")} for r in selected],
                   "limitations":"Validation only; 20 balanced inputs (first two per class) from frozen 500. Transformations assume labels are preserved. Severe pixelation/blur may destroy class evidence. No independent OOD data; uncertainty scores are not OOD detectors."})
    (ROOT/"ml/reliability/results.json").write_text(json.dumps(report,separators=(",",":"))+"\n")
    rows = [{"mode":mode,"label":title,"accuracies":[c["metrics"]["accuracy"] for c in report["conditions"] if c["mode"] == mode]} for mode,title in [("darken","Darken"),("blur","Blur"),("pixelate","Pixelate")]]
    summary = {"clean": clean, "shift":{"count":len(selected),"cleanAccuracy":report["conditions"][0]["metrics"]["accuracy"],"rows":rows,"strongBlur":next(c["metrics"] for c in report["conditions"] if c["mode"] == "blur" and c["strength"] == 3)}}
    (ROOT/"apps/web/src/data/reliabilitySummary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("clean uncertainty",clean,"shift",rows,flush=True)


if __name__ == "__main__":
    main()
