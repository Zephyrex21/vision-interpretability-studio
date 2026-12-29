"""Reproducible intervals and selective classification on frozen predictions.
An external report may be supplied; overlap checks do not establish independence.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'ml/evaluation/results/imagenette-val-500.json'
OUTPUT = ROOT / 'apps/web/src/data/scientificValidation.json'


def wilson(correct, total):
    if not total:
        return None
    p = correct / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt((p * (1-p) + z*z/(4*total))/total) / denominator
    return [max(0, center-half), min(1, center+half)]


def selective(records, threshold):
    accepted = [r for r in records if max(r['probabilities']) >= threshold]
    correct = sum(r['prediction'] == r['label'] for r in accepted)
    return dict(threshold=threshold, total=len(records), accepted=len(accepted), correct=correct,
                coverage=len(accepted)/len(records), accuracy=correct/len(accepted) if accepted else None,
                interval=wilson(correct, len(accepted)))


def report(data, reference, source_hash):
    labels = reference['model']['labels']
    if data['model']['sha256'] != reference['model']['sha256'] or data['model']['labels'] != labels:
        raise ValueError('Expected the frozen ResNet-18 artifact and identical label order')
    rows = data['records']
    if len(rows) < 20 or len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('Require at least 20 distinct byte hashes')
    groups = [[] for _ in labels]
    for r in rows:
        p = r['probabilities']
        if (len(p) != len(labels) or not all(math.isfinite(x) and 0 <= x <= 1 for x in p)
                or abs(sum(p)-1) > 1e-4 or not 0 <= r['label'] < len(labels)
                or r['prediction'] != max(range(len(p)), key=p.__getitem__)):
            raise ValueError('Invalid prediction record')
        groups[r['label']].append(r)
    if any(len(g) < 2 for g in groups):
        raise ValueError('Require at least two examples per class for disjoint subsets')
    calibration, holdout = [], []
    rng = random.Random(42)
    for g in groups:
        g.sort(key=lambda r: r['sha256'])
        rng.shuffle(g)
        calibration.extend(g[:len(g)//2])
        holdout.extend(g[len(g)//2:])
    thresholds = [0, .5, .7, .8, .9, .95, .99]
    choices = [selective(calibration, t) for t in thresholds]
    eligible = [x for x in choices if x['accepted'] >= 20 and x['accuracy'] >= .98]
    chosen = max(eligible, key=lambda x: x['coverage']) if eligible else None
    # Bootstrap resamples within true-label strata, preserving balanced sampling.
    samples = []
    for _ in range(2000):
        samples.append(sum(r['prediction'] == r['label'] for g in groups for r in rng.choices(g, k=len(g))) / len(rows))
    samples.sort()
    correct = sum(r['prediction'] == r['label'] for r in rows)
    overlap = len({r['sha256'] for r in rows} & {r['sha256'] for r in reference['records']})
    return dict(schemaVersion=1, sourceSha256=source_hash, modelSha256=data['model']['sha256'],
                count=len(rows), correct=correct, accuracy=correct/len(rows),
                bootstrap95=[samples[49], samples[1949]], bootstrapReplicates=2000,
                seed=42, referenceByteOverlap=overlap,
                independentTestVerified=False, labels=labels,
                perClass=[dict(label=label, total=len(g), correct=sum(r['label']==r['prediction'] for r in g),
                               interval=wilson(sum(r['label']==r['prediction'] for r in g), len(g))) for label,g in zip(labels,groups)],
                calibrationCount=len(calibration), holdoutCount=len(holdout), selectionTargetAccuracy=.98, minAcceptedCalibration=20,
                calibration=choices, holdout=[selective(holdout,t) for t in thresholds],
                policy=selective(holdout,chosen['threshold']) if chosen else None,
                limitations=['Checkpoint-selection validation is not independent test evidence.',
                             'Byte-hash overlap with the frozen reference does not rule out training or perceptual duplicates.',
                             'Intervals quantify sampled variation, not dataset shift. The selective threshold is a confidence heuristic, not an OOD detector.'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, default=REFERENCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.report.resolve() != REFERENCE.resolve() and args.output.resolve() == OUTPUT.resolve():
        parser.error("External reports require a separate --output path")
    raw = args.report.read_bytes()
    result = report(json.loads(raw), json.loads(REFERENCE.read_text()), hashlib.sha256(raw).hexdigest())
    if args.check:
        assert json.loads(args.output.read_text()) == result, 'Scientific snapshot stale'
    else:
        args.output.write_text(json.dumps(result, indent=2)+'\n')

if __name__ == '__main__':
    main()
