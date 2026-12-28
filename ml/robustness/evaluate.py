"""Deterministic corruption and local WASM runtime pilot for the shipped model."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/evaluation"))
# Load the existing evaluation module explicitly (this file also has that name).
import importlib.util
spec = importlib.util.spec_from_file_location("vision_eval", ROOT / "ml/evaluation/evaluate.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)

CONDITIONS = [("clean", 0), ("brightness", 0.65), ("brightness", 0.35),
              ("gaussian_noise", 0.04), ("gaussian_noise", 0.10),
              ("gaussian_blur", 1.0), ("gaussian_blur", 3.0)]


def corrupt(image, kind, severity, seed):
    if kind == "clean":
        return image.copy()
    if kind == "brightness":
        return np.clip(image * severity, 0, 1).astype(np.float32)
    if kind == "gaussian_noise":
        noise = np.random.default_rng(seed).normal(0, severity, size=image.shape)
        return np.clip(image + noise, 0, 1).astype(np.float32)
    if kind == "gaussian_blur":
        rgb = Image.fromarray(np.rint(image.transpose(1, 2, 0)*255).astype(np.uint8))
        return np.asarray(rgb.filter(ImageFilter.GaussianBlur(severity)), dtype=np.float32).transpose(2,0,1)/255
    raise ValueError("Unknown corruption")


def robustness_metrics(y, clean, perturbed):
    y, clean, perturbed = map(np.asarray, (y, clean, perturbed))
    if not len(y) or not (y.shape == clean.shape == perturbed.shape):
        raise ValueError("Invalid prediction arrays")
    correct = clean == y
    changes = clean != perturbed
    failure = perturbed != y
    return {"n": int(y.size), "correct": int((~failure).sum()),
            "accuracy": float((~failure).mean()), "prediction_flips": int(changes.sum()),
            "flip_rate": float(changes.mean()), "initially_correct": int(correct.sum()),
            "initially_correct_now_wrong": int((correct & failure).sum()),
            "conditional_failure_rate": float(failure[correct].mean()) if correct.any() else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "ml/evaluation/results/imagenette-val-500.json")
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--attack-dir", type=Path, required=True)
    args = p.parse_args()
    if args.count < 10:
        p.error("Use at least ten images")
    records = v.load_manifest(args.manifest, args.dataset_root, 10)
    records = [records[i] for i in v.select_explanation_indices(records, args.count, args.seed)]
    inputs = np.stack([v.preprocess(args.dataset_root / r["path"]) for r in records])
    y = np.array([r["label"] for r in records])
    rows = []
    init_start = time.perf_counter()
    with v.OfflineRuntime() as runtime:
        init_ms = (time.perf_counter()-init_start)*1000
        for kind, severity in CONDITIONS:
            corrupted = np.stack([corrupt(x, kind, severity, args.seed+i) for i, x in enumerate(inputs)])
            logits = np.concatenate([runtime.infer(corrupted[i:i+8])[0] for i in range(0,len(inputs),8)])
            if not np.isfinite(logits).all():
                raise ValueError("Non-finite logits")
            predictions = logits.argmax(axis=1)
            if kind == "clean":
                clean = predictions
            rows.append({"kind":kind, "severity":severity, **robustness_metrics(y, clean, predictions),
                         "predictions": predictions.tolist()})
            print(kind, severity, rows[-1]["accuracy"], flush=True)
        # Same single crop for each call; Python/Node IPC included, not browser timings.
        test = inputs[:1]
        for _ in range(3):
            runtime.infer(test)
        timings = []
        for _ in range(20):
            start = time.perf_counter()
            runtime.infer(test)
            timings.append((time.perf_counter()-start)*1000)
        info = runtime.info
    args.attack_dir.mkdir(parents=True, exist_ok=True)
    attack_records = []
    for j, i in enumerate(v.select_explanation_indices(records, 10, args.seed+1)):
        filename = f"input-{j:02}.f32"
        inputs[i].astype("<f4").transpose(1,2,0).copy().tofile(args.attack_dir / filename)
        attack_records.append({**records[i], "input":filename, "wasm_prediction":int(clean[i])})
    (args.attack_dir / "manifest.json").write_text(json.dumps(attack_records))
    report = {"schema_version":1, "source_manifest":args.manifest.name, "seed":args.seed,
              "n":len(records), "records":records, "conditions":rows,
              "runtime":{"provider":"Node ONNX WASM single thread", "node":info.get("node"),
                         "ort":info.get("ort"), "platform":platform.platform(), "processor":platform.machine(),
                         "python":platform.python_version(), "numpy":np.__version__, "pillow":pillow_version,
                         "model_bytes":v.MODEL.stat().st_size, "model_sha256":v.sha256(v.MODEL),
                         "local_startup_ms":init_ms, "warm_calls":len(timings),
                         "warm_p50_ms":float(np.percentile(timings,50)), "warm_p95_ms":float(np.percentile(timings,95)),
                         "warm_times_ms":timings},
              "limitations":["Checkpoint selection validation subset; not independent test.",
                             "Corruptions applied after crop; not standard ImageNet-C.",
                             "Runtime includes local IPC and file I/O; not browser or network latency."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(report["runtime"], flush=True)


if __name__ == "__main__":
    main()
