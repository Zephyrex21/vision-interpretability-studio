"""Generate the UI's compact static benchmark summary from checked-in reports."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
corruption = json.loads((HERE / "corruptions.json").read_text())
fgsm = json.loads((HERE / "fgsm.json").read_text())
runtime = json.loads((HERE / "runtime.json").read_text())
names = {"clean": "Clean", "brightness": "Brightness ×", "gaussian_noise": "Noise σ=", "gaussian_blur": "Blur r="}
summary = {"corruptionCount": corruption["n"], "corruptions": [
    {"label": names[row["kind"]] + (str(row["severity"]) if row["kind"] != "clean" else ""), "accuracy": row["accuracy"]}
    for row in corruption["conditions"]],
    "fgsmCount": fgsm["n"], "fgsm": [{"epsilon": row["epsilon"], "accuracy": row["accuracy"]} for row in fgsm["conditions"]],
    "runtime": {"p50": runtime["warm_p50_ms"], "p95": runtime["warm_p95_ms"]}}
(ROOT / "apps/web/src/data/robustnessBenchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
