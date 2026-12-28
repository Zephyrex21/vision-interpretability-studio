import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("robustness_eval", Path(__file__).with_name("evaluate.py"))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def test_corruption_reproducibility_and_bounds():
    image = np.full((3,160,160), 0.5, dtype=np.float32)
    first = r.corrupt(image, "gaussian_noise", 0.1, 42)
    assert np.array_equal(first, r.corrupt(image, "gaussian_noise", 0.1, 42))
    assert not np.array_equal(first, r.corrupt(image, "gaussian_noise", 0.1, 43))
    assert first.dtype == np.float32 and first.min() >= 0 and first.max() <= 1
    np.testing.assert_allclose(r.corrupt(image,"brightness",0.65,42), 0.325)
    np.testing.assert_allclose(image, 0.5)
    assert r.corrupt(image,"gaussian_blur",3,42).shape == image.shape


def test_conditional_denominator():
    m = r.robustness_metrics([0,1,2,3], [0,1,3,3], [1,1,2,0])
    assert m["correct"] == 2 and m["initially_correct"] == 3
    assert m["prediction_flips"] == 3
    assert m["initially_correct_now_wrong"] == 2
    assert m["conditional_failure_rate"] == pytest.approx(2/3)
    assert r.robustness_metrics([0], [1], [0])["conditional_failure_rate"] is None
