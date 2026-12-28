import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("build_dashboard", Path(__file__).with_name("build_dashboard.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_generated_dashboard_matches_hashed_sources():
    data = module.build()
    assert data == json.loads(module.OUTPUT.read_text())
    assert data["dataset"]["count"] == 500
    assert len(data["errors"]) == 20
    assert len(data["faithfulness"]["fractions"]) == 6


def test_inconsistent_confusion_matrix_is_rejected():
    metrics = module.build()["models"]["resnet18"]["classification"]
    metrics["confusion_matrix"][0][0] += 1
    with pytest.raises(ValueError, match="Confusion count mismatch"):
        module.validate_classification(metrics, 500, 10)
