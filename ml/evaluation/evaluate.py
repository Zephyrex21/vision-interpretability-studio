"""Reproducible CPU-only classification and explanation evaluation for the exported ResNet-18."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "apps/web"
MODEL = WEB / "public/models/model_gradcam.onnx"
LABELS_FILE = WEB / "src/data/classLabels.json"
WEIGHTS_FILE = WEB / "src/data/fcWeights.json"
SAMPLES = WEB / "public/samples"
SYNSETS = (
    "n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
    "n03394916", "n03417042", "n03425413", "n03445777", "n03888257",
)
LAST_ACTIVATION = "/backbone/layer4/layer4.1/relu_1/Relu_output_0"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
METHODS = ("gradcam", "gradcam_plus_plus", "random")
DATASET_SOURCE = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def preprocess(path: Path) -> np.ndarray:
    """Replicate torchvision's PIL Resize(182), CenterCrop(160), ToTensor."""
    with Image.open(path) as source:
        image = source.convert("RGB")
        width, height = image.size
        if width <= height:
            resized = (182, int(182 * height / width))
        else:
            resized = (int(182 * width / height), 182)
        image = image.resize(resized, Image.Resampling.BILINEAR)
        x, y = (round((dim - 160) / 2) for dim in resized)
        image = image.crop((x, y, x + 160, y + 160))
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits.astype(np.float64) - logits.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def dataset_manifest(root: Path, labels: list[str], limit: int, seed: int, bundled: bool):
    """Balanced deterministic selection; exclude byte-identical bundled demos."""
    if bundled:
        records = [
            (path, labels.index(path.stem.split("_", 2)[2].replace("_", " ")))
            for path in sorted(root.glob("sample_*.jpg"))
        ]
        if not records:
            raise ValueError("No bundled demo images found")
        return [
            {"path": path.relative_to(root).as_posix(), "label": label, "sha256": sha256(path)}
            for path, label in records
        ], 0

    demo_hashes = {sha256(path) for path in SAMPLES.glob("*.jpg")}
    candidates = []
    excluded = 0
    rng = random.Random(seed)
    for index, synset in enumerate(SYNSETS):
        folder = root / synset
        if not folder.is_dir():
            raise ValueError(f"Missing expected Imagenette class directory: {synset}")
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        rng.shuffle(paths)
        cap = len(paths) if limit == 0 else limit // len(labels) + int(index < limit % len(labels))
        selected = []
        for path in paths:
            if len(selected) >= cap:
                break
            digest = sha256(path)
            if digest in demo_hashes:
                excluded += 1
                continue
            selected.append({"path": path.relative_to(root).as_posix(), "label": index, "sha256": digest})
        if len(selected) < cap and limit:
            raise ValueError(f"Not enough non-demo images in {synset} for the requested balanced sample")
        candidates.extend(selected)
    rng.shuffle(candidates)
    return candidates, excluded


def load_manifest(path: Path, root: Path, class_count: int):
    raw = json.loads(path.read_text())
    records = raw.get("records", raw.get("manifest", [])) if isinstance(raw, dict) else raw
    result = []
    seen = set()
    for item in records:
        rel = item["path"]
        file = (root / rel).resolve()
        if not file.is_relative_to(root.resolve()) or rel in seen:
            raise ValueError(f"Invalid or duplicate manifest path: {rel}")
        if not 0 <= item["label"] < class_count or sha256(file) != item["sha256"]:
            raise ValueError(f"Manifest hash or label mismatch: {rel}")
        seen.add(rel)
        result.append({key: item[key] for key in ("path", "label", "sha256")})
    if not result:
        raise ValueError("Manifest has no records")
    return result


def classification_metrics(y: np.ndarray, probs: np.ndarray, bins: int = 10):
    k = probs.shape[1]
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == y
    matrix = np.zeros((k, k), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    support = matrix.sum(axis=1)
    tp = matrix.diagonal()
    precision = np.divide(tp, matrix.sum(axis=0), out=np.zeros(k), where=matrix.sum(axis=0) > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k), where=precision + recall > 0)
    calibration = []
    groups = np.minimum((conf * bins).astype(int), bins - 1)
    for index in range(bins):
        mask = groups == index
        count = int(mask.sum())
        calibration.append({
            "lo": index / bins, "hi": (index + 1) / bins, "count": count,
            "accuracy": float(correct[mask].mean()) if count else None,
            "confidence": float(conf[mask].mean()) if count else None,
        })
    ece = sum(x["count"] * abs(x["accuracy"] - x["confidence"]) for x in calibration if x["count"]) / len(y)
    one_hot = np.eye(k)[y]
    return {
        "accuracy": float(correct.mean()), "macro_f1": float(f1[support > 0].mean()),
        "macro_recall": float(recall[support > 0].mean()), "ece_10_bins": float(ece),
        "brier_multiclass": float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))),
        "negative_log_likelihood": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1)).mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": [
            {"support": int(support[i]), "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i in range(k)
        ],
        "calibration_bins": calibration,
    }


def normalize_map(cam):
    cam = np.maximum(cam, 0)
    span = cam.max() - cam.min()
    return (cam - cam.min()) / span if span > 1e-8 else np.zeros_like(cam)


def explanation_maps(activation: np.ndarray, weights: np.ndarray, target: int):
    """CAM and normalized Grad-CAM++ for this specific GAP/linear last layer."""
    row = weights[target]
    grad = row / (activation.shape[1] * activation.shape[2])
    positive = np.maximum(grad, 0)
    pp_weights = activation.shape[1] * activation.shape[2] * positive / (
        2 + activation.sum(axis=(1, 2)) * positive
    )
    return {
        "gradcam": normalize_map(np.einsum("c,chw->hw", row, activation)),
        "gradcam_plus_plus": normalize_map(np.einsum("c,chw->hw", pp_weights, activation)),
    }


def perturbation_inputs(image: np.ndarray, rank: np.ndarray, steps: int):
    """Shared non-overlapping 5×5 patch protocol, constant gray baseline."""
    if image.shape != (3, 160, 160) or sorted(rank.tolist()) != list(range(25)):
        raise ValueError("Expected model image and permutation of 25 CAM cells")
    fractions = np.linspace(0, 1, steps + 1)
    masks = np.zeros((steps + 1, 160, 160), dtype=bool)
    for index, fraction in enumerate(fractions):
        for cell in rank[:round(fraction * 25)]:
            y, x = divmod(int(cell), 5)
            masks[index, y * 32:(y + 1) * 32, x * 32:(x + 1) * 32] = True
    insertion = np.where(masks[:, None], image[None], 0.5).astype(np.float32)
    deletion = np.where(masks[:, None], 0.5, image[None]).astype(np.float32)
    actual_fractions = masks.mean(axis=(1, 2))
    return actual_fractions, insertion, deletion


def auc(fractions, values):
    return float(np.sum(np.diff(fractions) * (values[:-1] + values[1:]) / 2))


def select_explanation_indices(records, count, seed):
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(record["label"], []).append(index)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < min(count, len(records)):
        for label in sorted(groups):
            if groups[label] and len(chosen) < count:
                chosen.append(groups[label].pop())
    return sorted(chosen)


class OfflineRuntime:
    """Persistent Node WASM bridge. Files are local, and Node refuses network fetches."""
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="vision-eval-")
        self.root = Path(self.tmp.name)
        self.process = subprocess.Popen(
            ["node", str(WEB / "scripts/evaluation-runner.mjs"), str(self.root), str(MODEL)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        try:
            self.info = self._response()
            if not self.info.get("ready"):
                raise RuntimeError("Offline runtime initialization failed")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _response(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Offline WASM runner closed unexpectedly")
        return json.loads(line)

    def infer(self, batch, with_activations=False):
        np.ascontiguousarray(batch, dtype="<f4").tofile(self.root / "input.f32")
        self.process.stdin.write(json.dumps({"count": len(batch), "withActivations": with_activations}) + "\n")
        self.process.stdin.flush()
        response = self._response()
        self.last_response = response
        logits = np.fromfile(self.root / "logits.f32", dtype="<f4").reshape(response["logits"])
        return [logits, np.fromfile(self.root / "activations.f32", dtype="<f4").reshape(response["activation"])] if with_activations else [logits]

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.tmp.cleanup()


def run(args):
    with OfflineRuntime() as runtime:
        return evaluate(args, runtime)


def evaluate(args, runtime):
    labels = json.loads(LABELS_FILE.read_text())
    root = args.dataset_root or SAMPLES
    bundled = args.dataset_root is None
    if args.manifest:
        records = load_manifest(args.manifest, root, len(labels))
        excluded = None
    else:
        records, excluded = dataset_manifest(root, labels, args.limit, args.seed, bundled)
    weights = np.array(json.loads(WEIGHTS_FILE.read_text())["weight"], dtype=np.float32)
    infer = runtime.infer
    explanation_indices = set(select_explanation_indices(records, args.explain, args.seed + 1))
    parity_dir = args.parity_dir
    if parity_dir:
        parity_dir.mkdir(parents=True, exist_ok=True)
    parity_records = []
    timings = []
    logits_list = []
    for start in range(0, len(records), args.batch):
        items = records[start:start + args.batch]
        batch = np.stack([preprocess(root / item["path"]) for item in items])
        tick = time.perf_counter()
        logits = infer(batch)[0]
        timings.append((time.perf_counter() - tick) / len(batch) * 1000)
        logits_list.extend(logits)
        if parity_dir:
            for offset, item in enumerate(items):
                if len(parity_records) >= args.parity_count:
                    break
                filename = f"input-{len(parity_records):03}.f32"
                batch[offset].astype("<f4").tofile(parity_dir / filename)
                parity_records.append({"path": item["path"], "input": filename, "logits": logits[offset].tolist()})
    logits = np.asarray(logits_list)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite model logits")
    probs = softmax(logits)
    predictions = probs.argmax(axis=1)
    y = np.array([r["label"] for r in records])
    metrics = classification_metrics(y, probs)
    for index, record in enumerate(records):
        record.update(prediction=int(predictions[index]), confidence=float(probs[index].max()), probabilities=probs[index].tolist())

    explanation_rows = []
    for index in sorted(explanation_indices):
        image = preprocess(root / records[index]["path"])
        _, acts = infer(image[None], True)
        target = int(predictions[index])
        maps = explanation_maps(acts[0], weights, target)
        rng = np.random.default_rng(args.seed + index)
        maps["random"] = rng.random((5, 5))
        flip_logits, flip_acts = infer(image[None, :, :, ::-1], True)
        flipped = explanation_maps(flip_acts[0], weights, target)
        entry = {"record_index": index, "target": target,
                 "flip_prediction_changed": bool(flip_logits.argmax() != target), "methods": {}}
        for method, cam in maps.items():
            order = np.argsort(-cam.flatten(), kind="stable")
            fractions, ins, dele = perturbation_inputs(image, order, args.steps)
            merged = np.concatenate([ins, dele])
            logits_arr = np.concatenate([infer(merged[i:i+args.batch])[0] for i in range(0, len(merged), args.batch)])
            values = softmax(logits_arr)[:, target]
            n = len(fractions)
            entry["methods"][method] = {
                "insertion_auc": auc(fractions, values[:n]),
                "deletion_auc": auc(fractions, values[n:]),
                "insertion_curve": values[:n].tolist(), "deletion_curve": values[n:].tolist(),
                "flip_map_similarity": float(1 - np.abs(cam - flipped[method][:, ::-1]).mean()) if method != "random" else None,
            }
        explanation_rows.append(entry)

    aggregates = {}
    for method in METHODS:
        if not explanation_rows:
            break
        rows = [r["methods"][method] for r in explanation_rows]
        aggregates[method] = {key: float(np.mean([r[key] for r in rows], axis=0)) if key.endswith("auc") else np.mean([r[key] for r in rows], axis=0).tolist()
                              for key in ("insertion_auc", "deletion_auc", "insertion_curve", "deletion_curve")}
        if method != "random":
            aggregates[method]["flip_map_similarity"] = float(np.mean([r["flip_map_similarity"] for r in rows]))
    if parity_dir:
        (parity_dir / "manifest.json").write_text(json.dumps(parity_records, indent=2) + "\n")

    return {
        "schema_version": 1,
        "dataset": {"name": "Imagenette 160", "split": "bundled validation demos" if bundled else args.split,
                    "source": None if bundled else args.source, "independent_test": False,
                    "sampling": "replayed manifest" if args.manifest else "bundled demos" if bundled else "seeded balanced sample excluding byte-identical demos",
                    "seed": args.seed, "count": len(records), "demo_hash_matches_encountered": excluded},
        "model": {"sha256": sha256(MODEL), "classifier_weights_sha256": sha256(WEIGHTS_FILE), "labels": labels},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version,
                        "onnxruntime_web": runtime.info.get("ort"), "node": runtime.info.get("node"), "provider": "wasm", "threads": 1},
        "protocol": {"preprocess": "PIL bilinear resize shortest=182, center crop=160, RGB CHW [0,1]",
                     "batch_size": args.batch, "calibration_bins": 10, "faithfulness_target": "original predicted class",
                     "gray_baseline": 0.5, "patch_grid": "5x5", "steps": args.steps,
                     "explanation_count": len(explanation_rows), "fractions": [round(i * 25 / args.steps) / 25 for i in range(args.steps + 1)]},
        "classification": metrics,
        "faithfulness": {"methods": aggregates, "records": explanation_rows},
        "runtime": {"mean_batch_ms_per_image": float(np.mean(timings)), "median_batch_ms_per_image": float(np.median(timings))},
        "limitations": ["Validation was used to select the checkpoint; no independent test-set claim.",
                        "Balanced sampling is not naturally weighted full-split accuracy.",
                        "Explanation metrics are specific to the gray-mask protocol and coarse map resolution.",
                        "PIL evaluation and browser canvas interpolation may differ.", "No OOD dataset evaluated."],
        "records": records,
    }


def markdown(report):
    d, m, f = report["dataset"], report["classification"], report["faithfulness"]
    lines = ["# Imagenette evaluation", "", f"**Split:** {d['split']} · **Images:** {d['count']} · **Seed:** {d['seed']}",
             "", "This is validation evidence, not an independent test-set result.", "",
             "| Classification metric | Result |", "| --- | ---: |",
             f"| Accuracy | {m['accuracy']:.2%} |", f"| Macro F1 | {m['macro_f1']:.4f} |",
             f"| Macro recall | {m['macro_recall']:.4f} |", f"| ECE (10 bins; lower better) | {m['ece_10_bins']:.4f} |",
             f"| Multiclass Brier (lower better) | {m['brier_multiclass']:.4f} |",
             f"| Negative log-likelihood | {m['negative_log_likelihood']:.4f} |", "",
             "## Per-class results", "", "| Class | Support | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: | ---: |"]
    for label, row in zip(report["model"]["labels"], m["per_class"]):
        lines.append(f"| {label} | {row['support']} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |")
    lines += ["", f"## Explanation evaluation ({report['protocol']['explanation_count']} images)", "",
              "Original predicted class; 5×5 gray patch baseline. Insertion: higher is better. Deletion: lower is better.", "",
              "| Method | Insertion AUC ↑ | Deletion AUC ↓ | Flip-aligned similarity ↑ |", "| --- | ---: | ---: | ---: |"]
    for method, row in f["methods"].items():
        similarity = f"{row['flip_map_similarity']:.4f}" if "flip_map_similarity" in row else "—"
        lines.append(f"| {method} | {row['insertion_auc']:.4f} | {row['deletion_auc']:.4f} | {similarity} |")
    lines += ["", "The JSON report contains the confusion matrix, calibration bins, exact image hashes, predictions and per-image attribution curves.",
              "", "## Limitations", ""] + [f"- {x}" for x in report["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, help="Imagenette validation directory containing synset folders; omit for bundled demos")
    parser.add_argument("--split", default="Imagenette validation (checkpoint selection)")
    parser.add_argument("--source", default=DATASET_SOURCE)
    parser.add_argument("--limit", type=int, default=500, help="Balanced sample size; 0 = entire split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--explain", type=int, default=30)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--manifest", type=Path, help="Replay image paths and hashes from an existing report")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parity-dir", type=Path, help="Optional temporary identical float32 inputs for JS engine parity")
    parser.add_argument("--parity-count", type=int, default=5)
    args = parser.parse_args()
    if args.limit < 0 or args.explain < 0 or not 1 <= args.steps <= 25 or not 1 <= args.batch <= 128 or args.parity_count < 0:
        parser.error("Invalid evaluation limits")
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    args.output.with_suffix(".md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
