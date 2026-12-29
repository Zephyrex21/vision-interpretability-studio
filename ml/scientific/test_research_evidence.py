import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from research_evidence import auc, holm, sign_test, scale, generate, OUTPUT


def test_auroc_direction_and_ties():
    assert auc([0, 0.2], [.8, 1]) == 1
    assert auc([.8, 1], [0, .2]) == 0
    assert auc([.5], [.5]) == .5


def test_sign_and_holm():
    assert sign_test([1, 2, 0]) == (2, 0, 1, .5)
    assert sign_test([0, 0]) == (0, 0, 2, 1.)
    assert holm([.01, .04, .03]) == [.03, .06, .06]


def test_temperature_preserves_ranking():
    for t in [.5, 1, 2, 5]:
        p = scale([.1, .7, .2], t)
        assert abs(sum(p)-1) < 1e-12
        assert p.index(max(p)) == 1


def test_frozen_evidence():
    data = generate()
    assert data == json.loads(OUTPUT.read_text())
    assert data['ood']['id']['count'] == 500
    assert data['ood']['ood']['count'] == 300
    assert data['ood']['ood']['accepted'] == 86
    assert data['calibration']['before']['accuracy'] == data['calibration']['after']['accuracy']
    assert all(r['n'] == 30 and r['wins'] + r['losses'] + r['ties'] == 30 for r in data['attribution'])
