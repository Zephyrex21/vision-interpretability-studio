import importlib.util
from pathlib import Path

import numpy as np

# Avoid collisions with the two other evaluate.py modules in this repository.
spec = importlib.util.spec_from_file_location("reliability_evaluate", Path(__file__).with_name("evaluate.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_error_auroc_handles_ties_and_single_class():
    errors = np.array([True, False, False])
    assert module.error_auroc(np.array([.5, .5, .25]), errors) == .75
    assert module.error_auroc(np.array([.5]), np.array([True])) is None


def test_high_score_errors_are_counted_even_when_confident():
    values = np.array([[.95,.05,0,0,0,0,0,0,0,0], [.95,.05,0,0,0,0,0,0,0,0]])
    stats = module.summarize(values, np.array([0,1]))
    assert stats["accuracy"] == .5
    assert stats["highScore"] == {"threshold":.9,"count":2,"errors":1}
    assert stats["entropyAuroc"] == .5
