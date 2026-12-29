"""Run a predefined far-OOD benchmark, using actual held-out handwritten digits.
Requires scikit-learn (only for the bundled UCI test data); no network required.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version
import sklearn
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ml/evaluation'))
from evaluate import OfflineRuntime, MODEL, sha256, softmax

OUTPUT = ROOT / 'ml/scientific/ood-digits.json'
SEED = 20261229
PER_DIGIT = 30


def run():
    data = load_digits()
    rng = random.Random(SEED)
    selected = []
    for label in range(10):
        indices = [int(i) for i in np.flatnonzero(data.target == label)]
        selected.extend(rng.sample(indices, PER_DIGIT))
    selected.sort()
    raw = np.column_stack((data.data, data.target)).astype('uint8')
    records = []
    with OfflineRuntime() as runtime:
        for start in range(0, len(selected), 12):
            indices = selected[start:start+12]
            inputs = []
            for i in indices:
                # Scale intensity 0..16 to 0..255; same resize/crop as Imagenette.
                image = Image.fromarray(np.rint(data.images[i] * 255 / 16).astype('uint8'))
                crop = image.convert('RGB').resize((182, 182), Image.Resampling.BILINEAR).crop((11, 11, 171, 171))
                inputs.append(np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255)
            probs = softmax(runtime.infer(np.stack(inputs))[0])
            if not np.isfinite(probs).all():
                raise ValueError('Nonfinite output')
            for i, p in zip(indices, probs):
                records.append(dict(index=i, digit=int(data.target[i]),
                                    source_sha256=hashlib.sha256(raw[i].tobytes()).hexdigest(),
                                    prediction=int(p.argmax()), probabilities=p.tolist()))
            print(f'{len(records)}/{len(selected)}', flush=True)
        env = runtime.info
    return dict(schema_version=1, dataset='UCI Optical Recognition of Handwritten Digits — scikit-learn bundled 1797-record test subset',
                citation='Alpaydin & Kaynak (1998), https://doi.org/10.24432/C50P49, CC BY 4.0',
                dataset_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), dataset_count=len(raw),
                selection_seed=SEED, per_digit=PER_DIGIT, model_sha256=sha256(MODEL),
                preprocessing='8x8 intensity scale 0..16 to 0..255 (round); replicate RGB; PIL bilinear 182x182; center crop 160; float32 NCHW [0,1]',
                environment=dict(sklearn=sklearn.__version__, numpy=np.__version__, pillow=pillow_version, node=env['node'], ort=env['ort']),
                limitations=['Real but low-resolution far-OOD handwriting, not natural-image near-OOD.', 'Digit labels are not in the Imagenette class space; no classifier accuracy is reported.'],
                records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + '\n')
