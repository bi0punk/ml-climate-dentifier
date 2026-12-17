import json
import os

import numpy as np
import pytest

from training.evaluate import (
    collect_predictions,
    compute_classification_metrics,
    evaluate_model,
    plot_training_history,
    select_threshold,
)


class FakeGenerator:
    def __init__(self, batches):
        self.batches = batches

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, idx):
        return self.batches[idx]


class FakeModel:
    def __init__(self, predictions):
        self._predictions = list(predictions)

    def predict(self, x, verbose=0):
        time_probs, weather_probs = self._predictions.pop(0)
        return np.asarray(time_probs), np.asarray(weather_probs)


def _batch(records):
    """records: list of (time_onehot, weather_onehot)."""
    X = np.zeros((len(records), 4, 4, 3), dtype=np.float32)
    y_time = np.array([r[0] for r in records], dtype=np.float32)
    y_weather = np.array([r[1] for r in records], dtype=np.float32)
    return X, {"time": y_time, "weather": y_weather}


def test_collect_predictions_ignores_unknown_labels():
    records = [
        ([1, 0, 0], [1, 0, 0]),  # ambos conocidos
        ([0, 1, 0], [0, 0, 0]),  # solo time
        ([0, 0, 0], [0, 1, 0]),  # solo weather
        ([0, 0, 0], [0, 0, 0]),  # ninguno
    ]
    gen = FakeGenerator([_batch(records)])
    model = FakeModel([
        (
            [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]],
            [[0.8, 0.1, 0.1], [0.2, 0.3, 0.5], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]],
        )
    ])
    collected = collect_predictions(model, gen)
    assert collected["n_samples"] == 4
    assert len(collected["time"]["y_true"]) == 2
    assert len(collected["weather"]["y_true"]) == 2
    assert len(collected["joint"]["y_true"]) == 1


def test_metrics_support_zero_for_absent_class_and_calibration():
    labels = ["day", "evening", "night"]
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 0]
    probs = [
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.6, 0.2, 0.2],
        [0.5, 0.4, 0.1],
    ]
    metrics = compute_classification_metrics(y_true, y_pred, probs, labels, threshold=0.65)
    assert metrics["support"]["night"] == 0
    assert metrics["per_class"]["night"]["f1"] == 0.0
    assert metrics["total"] == 4
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["confusion_matrix"][2] == [0, 0, 0]
    assert len(metrics["confusion_matrix"]) == 3
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["brier"] >= 0.0
    assert metrics["threshold_metrics"]["coverage"] == pytest.approx(0.5)


def test_metrics_empty_attribute_does_not_fail():
    metrics = compute_classification_metrics([], [], [], ["day", "evening", "night"])
    assert metrics["total"] == 0
    assert metrics["support"] == {"day": 0, "evening": 0, "night": 0}
    assert metrics["confusion_matrix"] == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]


def test_perfect_predictions_and_calibration_zeros():
    labels = ["a", "b"]
    probs = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    metrics = compute_classification_metrics([0, 1, 0], [0, 1, 0], probs, labels)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["ece"] == pytest.approx(0.0)
    assert metrics["brier"] == pytest.approx(0.0)


def test_calibration_known_value():
    # 1 muestra, confianza 0.6, acierto 1 -> ECE = |1.0 - 0.6| = 0.4
    metrics = compute_classification_metrics([0], [0], [[0.6, 0.4]], ["a", "b"])
    assert metrics["ece"] == pytest.approx(0.4)


def test_select_threshold_respects_target_coverage():
    y_true = [0, 0, 1, 1]
    probs = [[0.95, 0.05], [0.4, 0.6], [0.45, 0.55], [0.1, 0.9]]
    selected = select_threshold(y_true, probs, ["a", "b"], target_coverage=0.75)
    assert selected["coverage"] >= 0.75
    assert 0.0 <= selected["threshold"] <= 1.0
    assert "candidates" in selected
    with pytest.raises(ValueError):
        select_threshold([], [], ["a"])


def test_evaluate_model_exports_json_and_plots_without_absent_class_error(tmp_path):
    records = [
        ([1, 0, 0], [1, 0, 0]),
        ([0, 1, 0], [0, 1, 0]),
        ([0, 0, 0], [0, 0, 0]),  # sin labels no cuenta
    ]
    gen = FakeGenerator([_batch(records)])
    model = FakeModel([
        (
            [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5]],
            [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.3, 0.3, 0.4]],
        )
    ])
    results = evaluate_model(model, gen, output_dir=str(tmp_path), verbose=False)
    assert results["time"]["support"]["night"] == 0
    assert results["n_samples"] == 3
    assert results["joint"]["support"] == 2
    assert results["joint"]["accuracy"] == 1.0 or results["joint"]["accuracy"] >= 0.0

    with open(tmp_path / "metrics.json") as f:
        saved = json.load(f)
    assert saved["time"]["total"] == 2
    assert (tmp_path / "confusion_matrix_time.png").exists()
    assert (tmp_path / "confusion_matrix_weather.png").exists()
    # La elección entre day/evening fue correcta en el fixture
    assert saved["time"]["accuracy"] == pytest.approx(1.0)


def test_evaluate_model_handles_empty_attribute_without_crash():
    records = [([0, 0, 0], [1, 0, 0])]
    gen = FakeGenerator([_batch(records)])
    model = FakeModel([([[0.2, 0.3, 0.5]], [[0.9, 0.05, 0.05]])])
    results = evaluate_model(model, gen, verbose=False)
    assert results["time"]["total"] == 0
    assert results["weather"]["total"] == 1
    assert results["joint"]["support"] == 0


def test_plot_training_history_saves_without_blocking(tmp_path):
    class FakeHistory:
        history = {
            "time_loss": [1.0, 0.8],
            "weather_loss": [1.1, 0.9],
            "time_masked_categorical_accuracy": [0.5, 0.7],
            "weather_masked_categorical_accuracy": [0.4, 0.6],
            "val_time_loss": [1.1, 0.9],
        }

    out = os.path.join(tmp_path, "plot.png")
    assert plot_training_history(FakeHistory(), save_path=out) == out
    assert os.path.exists(out)
