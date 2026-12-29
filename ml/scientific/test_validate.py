import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from validate import REFERENCE, report, selective, wilson


def test_reference_is_not_independent_and_policy_uses_separate_subsets():
    data = json.loads(REFERENCE.read_text())
    result = report(data, data, 'test')
    assert result['count'] == 500 and result['correct'] == 480
    assert result['referenceByteOverlap'] == 500
    assert not result['independentTestVerified']
    assert result['calibrationCount'] == result['holdoutCount'] == 250
    assert result['bootstrap95'][0] <= .96 <= result['bootstrap95'][1]
    assert result['policy'] is not None
    assert result['policy']['total'] == 250


def test_empty_selective_acceptance():
    assert selective([{'probabilities':[.5,.5], 'prediction':0, 'label':1}], .99)['accuracy'] is None
    assert wilson(0,0) is None
    assert 0 <= wilson(8,10)[0] < .8 < wilson(8,10)[1] <= 1
