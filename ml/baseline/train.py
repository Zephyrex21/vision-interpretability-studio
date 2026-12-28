"""Train a small pooled-color/edge MLP on Imagenette's training split only."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/evaluation"))
from evaluate import preprocess, SYNSETS, sha256, classification_metrics  # noqa: E402


def features(chw):
    # 8x8 cell RGB averages and mean absolute grayscale horizontal/vertical edges.
    rgb = chw.reshape(3, 8, 20, 8, 20).mean(axis=(2, 4)).transpose(1, 2, 0)
    gray = chw.mean(axis=0)
    dx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    dy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    edges = np.stack([dx, dy]).reshape(2, 8, 20, 8, 20).mean(axis=(2, 4)).transpose(1, 2, 0)
    return np.concatenate([rgb, edges], axis=2).reshape(-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "ml/evaluation/results/imagenette-val-500.json")
    p.add_argument("--per-class", type=int, default=500)
    args = p.parse_args()
    rng = random.Random(42)
    paths = []
    for i, synset in enumerate(SYNSETS):
        files = sorted(x for x in (args.train / synset).iterdir() if x.suffix.lower() in (".jpeg", ".jpg", ".png"))
        rng.shuffle(files)
        paths.extend((f, i) for f in files[:args.per_class])
    rng.shuffle(paths)
    x = np.stack([features(preprocess(f)) for f, _ in paths])
    y = np.array([i for _, i in paths])
    scale = StandardScaler().fit(x)
    model = MLPClassifier(hidden_layer_sizes=(32,), random_state=42, max_iter=100, early_stopping=False, batch_size=128)
    model.fit(scale.transform(x), y)
    def rounded(a):
        return np.asarray(a).round(7).tolist()
    artifact = {"schema": 1, "input": 320, "hidden": 32, "mean": rounded(scale.mean_), "scale": rounded(scale.scale_),
                "w1": rounded(model.coefs_[0]), "b1": rounded(model.intercepts_[0]), "w2": rounded(model.coefs_[1]), "b2": rounded(model.intercepts_[1])}
    path = ROOT / "apps/web/public/models/pooled-mlp.json"
    path.write_text(json.dumps(artifact, separators=(",", ":")) + "\n")
    # Evaluate rounded exported weights, not sklearn's internal parameters.
    records = json.loads(args.manifest.read_text())["records"]
    val = []
    for r in records:
        filename = args.val / r["path"]
        if sha256(filename) != r["sha256"]:
            raise ValueError("Validation manifest mismatch")
        val.append(features(preprocess(filename)))
    val = np.stack(val)
    def forward(v):
        z = (v - np.array(artifact["mean"])) / np.array(artifact["scale"])
        logits = np.maximum(z @ np.array(artifact["w1"]) + artifact["b1"], 0) @ np.array(artifact["w2"]) + artifact["b2"]
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return logits, e / e.sum(axis=-1, keepdims=True)
    logits, probs = forward(val)
    metrics = classification_metrics(np.array([r["label"] for r in records]), probs)
    result = {"model": "Pooled MLP", "train_count": len(paths), "train_seed": 42,
              "train_split": "Imagenette 160 train", "validation_manifest": args.manifest.name,
              "validation_count": len(records), "artifact_sha256": sha256(path), "artifact_bytes": path.stat().st_size,
              "sklearn": sklearn.__version__, "numpy": np.__version__, "metrics": metrics,
              "training_manifest": [{"path": f.relative_to(args.train).as_posix(), "label": i} for f, i in paths],
              "parity": [{"features": rounded(val[j]), "logits": rounded(logits[j])} for j in range(5)],
              "limitations": "Non-independent validation; pooled features are deliberately weak. PIL and browser interpolation may differ."}
    (ROOT / "ml/baseline/results.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print("Training", len(paths), "validation", len(records), "accuracy", metrics["accuracy"], "macro F1", metrics["macro_f1"], "bytes", path.stat().st_size)


if __name__ == "__main__":
    main()
