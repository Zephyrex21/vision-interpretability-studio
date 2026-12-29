"""Deterministic evidence summary; no training, inference, or external dependencies."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import math
import random
from pathlib import Path

from validate import REFERENCE, ROOT, OUTPUT as SCIENCE, wilson

OOD = ROOT / 'ml/scientific/ood-digits.json'
OUTPUT = ROOT / 'apps/web/src/data/researchEvidence.json'
REPLICATES = 2000
SEED = 20261229


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values):
    values = sorted(values)
    return [values[int(.025 * len(values))], values[math.ceil(.975 * len(values))-1]]


def groups(rows, key):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return list(result.values())


def resample(strata, rng):
    return [r for g in strata for r in rng.choices(g, k=len(g))]


def auc(negative, positive):
    """OOD is positive. Half credit for equal scores."""
    if not negative or not positive:
        raise ValueError('Both populations required')
    ordered = sorted(negative)
    return sum((bisect_left(ordered, v) + bisect_right(ordered, v))/2 for v in positive) / (len(negative)*len(positive))


def score(p, mode):
    if mode == 'msp':
        return 1 - max(p)
    return -sum(x*math.log(x) for x in p if x > 0)/math.log(len(p))


def verify_records(rows, key, count):
    if len(rows) != count or len({r[key] for r in rows}) != count:
        raise ValueError('Unexpected count or duplicate records')
    for r in rows:
        p = r['probabilities']
        if len(p) != 10 or not all(math.isfinite(x) and 0 <= x <= 1 for x in p) or abs(sum(p)-1) > 1e-6 or max(range(10),key=p.__getitem__) != r['prediction']:
            raise ValueError('Invalid probability record')


def ood_analysis(id_rows, ood_rows, threshold):
    rng = random.Random(SEED)
    metrics = {}
    for mode in ('msp','entropy'):
        a = [[score(r['probabilities'], mode) for r in g] for g in groups(id_rows,'label')]
        b = [[score(r['probabilities'], mode) for r in g] for g in groups(ood_rows,'digit')]
        flatten = lambda gs: [x for g in gs for x in g]
        av, bv = flatten(a), flatten(b)
        sampled = [auc(resample(a,rng), resample(b,rng)) for _ in range(REPLICATES)]
        metrics[mode] = dict(auroc=auc(av,bv), interval=interval(sampled))
    def acceptance(rows):
        n = len(rows)
        accepted = sum(max(r['probabilities']) >= threshold for r in rows)
        return dict(count=n, accepted=accepted, rate=accepted/n, interval=wilson(accepted,n))
    return dict(id=acceptance(id_rows), ood=acceptance(ood_rows), threshold=threshold, metrics=metrics,
                oodClassCounts=dict(sorted(Counter(r['prediction'] for r in ood_rows).items())))


def sign_test(values):
    nonzero = [x for x in values if x != 0]
    n = len(nonzero)
    positive = sum(x > 0 for x in nonzero)
    p = min(1., 2 * sum(math.comb(n,k) for k in range(min(positive,n-positive)+1))/2**n) if n else 1.
    return positive, n-positive, len(values)-n, p


def holm(pvalues):
    adjusted = [1.] * len(pvalues)
    last = 0.
    for i, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        last = max(last, min(1., (len(pvalues)-i)*pvalues[index]))
        adjusted[index] = last
    return adjusted


def attribution_analysis(data):
    rows = data['faithfulness']['records']
    if len(rows) != 30 or len({r['record_index'] for r in rows}) != 30:
        raise ValueError('Unexpected attribution sample')
    results = []
    rng = random.Random(SEED)
    for method in ('gradcam','gradcam_plus_plus'):
        for metric in ('insertion_auc','deletion_auc'):
            paired = []
            for r in rows:
                label = data['records'][r['record_index']]['label']
                m, b = r['methods'][method][metric], r['methods']['random'][metric]
                paired.append(dict(label=label,value=(m-b) if metric == 'insertion_auc' else (b-m)))
            strata = groups(paired,'label')
            values = [x['value'] for x in paired]
            positive,negative,ties,p = sign_test(values)
            sampled = [sum(x['value'] for x in resample(strata,rng))/len(values) for _ in range(REPLICATES)]
            results.append(dict(method=method, metric=metric, n=len(values), meanDifference=sum(values)/len(values),
                                interval=interval(sampled), wins=positive, losses=negative,ties=ties, p=p))
    for r, adjusted in zip(results,holm([r['p'] for r in results])):
        r['holmP'] = adjusted
    return results


def scale(p, t):
    logits = [math.log(max(x,1e-300))/t for x in p]
    m = max(logits)
    exp = [math.exp(x-m) for x in logits]
    return [x/sum(exp) for x in exp]


def metrics(rows, t):
    pairs = [(r['label'],scale(r['probabilities'],t)) for r in rows]
    n = len(pairs)
    nll = -sum(math.log(max(p[y],1e-300)) for y,p in pairs)/n
    brier = sum(sum((v-(i==y))**2 for i,v in enumerate(p)) for y,p in pairs)/n
    bins = [[] for _ in range(10)]
    for y,p in pairs:
        c = max(p)
        bins[min(9,int(c*10))].append((c,p.index(c)==y))
    ece = sum(abs(sum(c for c,_ in b)-sum(ok for _,ok in b)) for b in bins)/n
    accuracy = sum(ok for b in bins for _,ok in b)/n
    return dict(nll=nll,brier=brier,ece=ece,accuracy=accuracy)


def calibration(rows):
    # Same sorted stratified split used by validate.py, with deterministic group order.
    cal, hold = [], []
    rng = random.Random(42)
    for label in range(10):
        g = sorted([r for r in rows if r['label']==label],key=lambda r:r['sha256'])
        rng.shuffle(g)
        cal.extend(g[:len(g)//2])
        hold.extend(g[len(g)//2:])
    grid = [i/20 for i in range(10,101)]
    t = min(grid,key=lambda t: metrics(cal,t)['nll'])
    return dict(temperature=t, calibrationCount=len(cal), holdoutCount=len(hold),
                grid=[.5,5,.05], before=metrics(hold,1), after=metrics(hold,t))


def round_tree(x):
    if isinstance(x,float):
        return round(x,9)
    if isinstance(x,list):
        return [round_tree(v) for v in x]
    if isinstance(x,dict):
        return {str(k):round_tree(v) for k,v in x.items()}
    return x


def generate():
    data = json.loads(REFERENCE.read_text())
    digits = json.loads(OOD.read_text())
    policy = json.loads(SCIENCE.read_text())['policy']
    if digits['model_sha256'] != data['model']['sha256'] or digits['model_sha256'] != digest(ROOT/'apps/web/public/models/model_gradcam.onnx'):
        raise ValueError('Model provenance mismatch')
    if digits['selection_seed'] != SEED or digits['per_digit'] != 30 or digits['dataset_count'] != 1797:
        raise ValueError('Unexpected OOD protocol')
    rows, dr = data['records'], digits['records']
    verify_records(rows,'sha256',500)
    verify_records(dr,'index',300)
    if Counter(r['digit'] for r in dr) != {i:30 for i in range(10)} or len({r['source_sha256'] for r in dr}) != 300:
        raise ValueError('Unexpected OOD class balance or duplicate source pixels')
    return round_tree(dict(schemaVersion=1, bootstrapReplicates=REPLICATES,
        sources=dict(imagenette=digest(REFERENCE), digits=digest(OOD), model=digits['model_sha256'], science=digest(SCIENCE)),
        dataset=dict(name=digits['dataset'], citation=digits['citation'], sha256=digits['dataset_sha256'], environment=digits['environment']),
        ood=ood_analysis(rows,dr,policy['threshold']),
        attribution=attribution_analysis(data), calibration=calibration(rows),
        limitations=['Frozen Imagenette validation records were used for checkpoint selection. No independent in-domain test.',
                     'OOD comparison uses real but low-resolution handwritten digits, not near-OOD natural images.',
                     'Bootstrap intervals are pointwise, not simultaneous; image-level resampling does not account for shared writers.',
                     'Attribution analysis is retrospective and uses a single seeded random baseline per image.',
                     'Temperature scaling is exploratory and is not enabled in live inference.']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    result = generate()
    if args.check:
        if json.loads(OUTPUT.read_text()) != result:
            raise SystemExit('Research evidence snapshot stale')
    else:
        OUTPUT.write_text(json.dumps(result,indent=2)+'\n')
