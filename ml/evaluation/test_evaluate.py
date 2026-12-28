import numpy as np
import pytest
from PIL import Image

from evaluate import (
    auc, classification_metrics, dataset_manifest, explanation_maps,
    load_manifest, perturbation_inputs, preprocess, select_explanation_indices, softmax, SYNSETS,
)


def test_classification_metrics_and_calibration():
    m = classification_metrics(np.array([0, 1, 1]), np.array([[0.8, 0.2], [0.25, 0.75], [0.9, 0.1]]))
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["confusion_matrix"] == [[1, 0], [1, 1]]
    assert m["macro_f1"] == pytest.approx(2 / 3)
    assert m["ece_10_bins"] == pytest.approx((0.2 + 0.25 + 0.9) / 3)
    assert sum(b["count"] for b in m["calibration_bins"]) == 3
    assert m["brier_multiclass"] == pytest.approx(np.mean([0.08, 0.125, 1.62]))


def test_softmax_is_finite_and_normalized():
    p = softmax(np.array([[1000.0, 1001.0], [-1000.0, -999.0]]))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.argmax(p, axis=1).tolist() == [1, 1]


def test_perturbation_endpoints_and_auc():
    image = np.ones((3, 160, 160), dtype=np.float32)
    fractions, ins, deletion = perturbation_inputs(image, np.arange(25), 5)
    np.testing.assert_allclose(fractions, np.linspace(0, 1, 6))
    np.testing.assert_allclose(ins[0], 0.5)
    np.testing.assert_allclose(ins[-1], image)
    np.testing.assert_allclose(deletion[0], image)
    np.testing.assert_allclose(deletion[-1], 0.5)
    assert auc(fractions, fractions) == pytest.approx(0.5)


def test_explanation_maps_are_finite_and_normalized():
    a = np.arange(50, dtype=np.float32).reshape(2, 5, 5)
    maps = explanation_maps(a, np.array([[1.0, 0.25]]), 0)
    for cam in maps.values():
        assert cam.shape == (5, 5)
        assert cam.min() == 0
        assert cam.max() == 1
    for cam in explanation_maps(a, np.array([[-1.0, -2.0]]), 0).values():
        assert np.count_nonzero(cam) == 0


def test_seeded_balanced_selection_and_manifest_hash(tmp_path):
    for k, synset in enumerate(SYNSETS):
        directory = tmp_path / synset
        directory.mkdir()
        for i in range(3):
            Image.new("RGB", (20, 20), (k * 20, i * 40, 100)).save(directory / f"{i}.png")
    labels = list(SYNSETS)
    first, _ = dataset_manifest(tmp_path, labels, 20, 7, False)
    second, _ = dataset_manifest(tmp_path, labels, 20, 7, False)
    assert first == second
    assert np.bincount([x["label"] for x in first]).tolist() == [2] * 10
    assert len(select_explanation_indices(first, 10, 9)) == 10
    assert {first[i]["label"] for i in select_explanation_indices(first, 10, 9)} == set(range(10))
    import json
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(first))
    assert load_manifest(manifest, tmp_path, 10) == first
    (tmp_path / first[0]["path"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash"):
        load_manifest(manifest, tmp_path, 10)


def test_preprocessing_rgb_shape_and_crop(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (364, 182), (255, 0, 127)).save(path)
    image = preprocess(path)
    assert image.shape == (3, 160, 160)
    assert image.dtype == np.float32
    np.testing.assert_allclose(image[:, 0, 0], [1, 0, 127 / 255])
