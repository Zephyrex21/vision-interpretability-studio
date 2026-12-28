"""Train a small, genuine RGB convolutional classifier using only NumPy.

Fixed Imagenette training sample; never select a checkpoint on validation.
Three stride-2 3x3 convolution layers, ReLU, global average pool, linear head.
"""
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/evaluation"))
from evaluate import preprocess, SYNSETS, sha256, classification_metrics, softmax  # noqa: E402

CHANNELS = (3, 12, 24, 48)
SIZE = 40


def input_tensor(chw):
    # Average 4x4 RGB blocks from the shared 160x160 crop, then map to [-1, 1].
    return (chw.reshape(3, SIZE, 4, SIZE, 4).mean(axis=(2, 4)).transpose(1, 2, 0) * 2 - 1).astype(np.float32)


def patches(x):
    n, h, w, c = x.shape
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = np.stack([pad[:, dy:dy+h:2, dx:dx+w:2, :] for dy in range(3) for dx in range(3)], axis=3)
    return cols.reshape(-1, 9*c)


def forward(x, params, cache=False):
    layers = []
    for i in range(3):
        n, h, w, _ = x.shape
        cols = patches(x)
        z = (cols @ params[2*i] + params[2*i+1]).reshape(n, h//2, w//2, CHANNELS[i+1])
        if cache:
            layers.append((x.shape, cols, z > 0))
        x = np.maximum(z, 0)
    pooled = x.mean(axis=(1, 2))
    logits = pooled @ params[6] + params[7]
    return logits, (layers, pooled, x.shape) if cache else x


def backward(d, params, saved):
    layers, pooled, shape = saved
    grads = [None]*8
    grads[6], grads[7] = pooled.T @ d, d.sum(axis=0)
    delta = np.broadcast_to((d @ params[6].T)[:, None, None, :] / (shape[1]*shape[2]), shape).copy()
    for i in reversed(range(3)):
        input_shape, cols, mask = layers[i]
        delta *= mask
        flat = delta.reshape(-1, CHANNELS[i+1])
        grads[2*i], grads[2*i+1] = cols.T @ flat, flat.sum(axis=0)
        if i:
            n, h, w, c = input_shape
            dcols = (flat @ params[2*i].T).reshape(n, h//2, w//2, 9, c)
            pad = np.zeros((n, h+2, w+2, c), dtype=np.float32)
            for dy in range(3):
                for dx in range(3):
                    pad[:, dy:dy+h:2, dx:dx+w:2, :] += dcols[:, :, :, dy*3+dx, :]
            delta = pad[:, 1:-1, 1:-1, :]
    return grads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--per-class", type=int, default=500)
    p.add_argument("--manifest", type=Path, default=ROOT/"ml/evaluation/results/imagenette-val-500.json")
    args = p.parse_args()
    if args.epochs < 1 or args.per_class < 1:
        raise ValueError("Positive epochs and training count required")
    rng = random.Random(42)
    paths = []
    for i, synset in enumerate(SYNSETS):
        files = sorted(f for f in (args.train/synset).iterdir() if f.suffix.lower() in (".jpeg", ".jpg", ".png"))
        rng.shuffle(files)
        paths.extend((f, i) for f in files[:args.per_class])
    rng.shuffle(paths)
    x = np.stack([input_tensor(preprocess(f)) for f, _ in paths])
    y = np.array([i for _, i in paths])
    training_digest = hashlib.sha256("\n".join(f"{f.relative_to(args.train).as_posix()} {i} {sha256(f)}" for f, i in paths).encode()).hexdigest()
    gen = np.random.default_rng(42)
    params = []
    for a, b in zip(CHANNELS, CHANNELS[1:]):
        params.extend([gen.normal(0, np.sqrt(2/(9*a)), (9*a, b)).astype(np.float32), np.zeros(b, np.float32)])
    params.extend([gen.normal(0, np.sqrt(2/CHANNELS[-1]), (CHANNELS[-1], 10)).astype(np.float32), np.zeros(10, np.float32)])
    m = [np.zeros_like(a) for a in params]
    v = [np.zeros_like(a) for a in params]
    step = 0
    history = []
    for epoch in range(args.epochs):
        start = time.perf_counter()
        correct, loss = 0, 0.
        lr = 0.003 * (0.2 + 0.8 * (1 + np.cos(np.pi*epoch/args.epochs))/2)
        order = gen.permutation(len(x))
        for pos in range(0, len(x), 64):
            idx = order[pos:pos+64]
            batch = x[idx].copy()
            flip = gen.random(len(idx)) < .5
            batch[flip] = batch[flip, :, ::-1, :]
            logits, saved = forward(batch, params, True)
            probs = softmax(logits).astype(np.float32)
            correct += int((logits.argmax(axis=1) == y[idx]).sum())
            loss -= float(np.log(np.maximum(probs[np.arange(len(idx)), y[idx]], 1e-12)).sum())
            probs[np.arange(len(idx)), y[idx]] -= 1
            grads = backward(probs/len(idx), params, saved)
            step += 1
            for k, g in enumerate(grads):
                m[k] = .9*m[k] + .1*g
                v[k] = .999*v[k] + .001*g*g
                params[k] -= lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        history.append({"epoch": epoch+1, "train_accuracy": correct/len(x), "train_loss": loss/len(x)})
        print(history[-1], "seconds", round(time.perf_counter()-start, 1), flush=True)
    # Export fixed final epoch; benchmark only the rounded artifact.
    rounded = [np.round(a, 6).astype(np.float32) for a in params]
    artifact = {"schema": 1, "size": SIZE, "channels": CHANNELS,
                "weights": [np.round(a.astype(np.float64), 6).reshape(-1).tolist() for a in rounded]}
    path = ROOT/"apps/web/public/models/compact-cnn.json"
    path.write_text(json.dumps(artifact, separators=(",", ":"))+"\n")
    records = json.loads(args.manifest.read_text())["records"]
    val = []
    for r in records:
        f = args.val/r["path"]
        if sha256(f) != r["sha256"]:
            raise ValueError("Validation manifest mismatch")
        val.append(input_tensor(preprocess(f)))
    val = np.stack(val)
    logits = np.concatenate([forward(val[i:i+64], rounded)[0] for i in range(0, len(val), 64)])
    metrics = classification_metrics(np.array([r["label"] for r in records]), softmax(logits))
    report = {"model": "Compact CNN", "train_count": len(x), "seed": 42, "epochs": args.epochs,
              "per_class": args.per_class, "train_manifest_sha256": training_digest,
              "validation_manifest_sha256": sha256(args.manifest), "validation_count": len(records),
              "artifact_sha256": sha256(path), "artifact_bytes": path.stat().st_size,
              "parameters": sum(a.size for a in rounded), "numpy": np.__version__, "python": platform.python_version(),
              "training_history": history, "metrics": metrics,
              "predicted_indices": logits.argmax(axis=1).tolist(),
              "parity": [{"path": records[j]["path"], "logits": logits[j].tolist()} for j in range(5)],
              "limitations": "Validation only; no independent test set. PIL/browser interpolation may differ."}
    (ROOT/"ml/compact_cnn/results.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")
    # A dependency-free deterministic fixture for the browser math tests.
    rgb = np.fromfunction(lambda y, x, c: (7*y+13*x+29*c) % 256, (160, 160, 3), dtype=int)
    synthetic_logits, activations = forward(input_tensor(rgb.transpose(2, 0, 1).astype(np.float32)/255)[None], rounded)
    target = 4
    raw = np.maximum(activations[0] @ rounded[6][:, target], 0)
    cam = (raw-raw.min())/(raw.max()-raw.min()) if raw.max()-raw.min() > 1e-12 else np.zeros_like(raw)
    (ROOT/"ml/compact_cnn/synthetic-parity.json").write_text(json.dumps({
        "input": "RGB(y,x,c)=(7*y+13*x+29*c)%256", "target": target,
        "logits": synthetic_logits[0].tolist(), "cam": cam.reshape(-1).tolist()
    }, indent=2)+"\n")
    print("validation", metrics["accuracy"], "macro F1", metrics["macro_f1"], "bytes", path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
