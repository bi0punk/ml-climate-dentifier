import numpy as np

from training.baselines import (
    FEATURE_NAMES,
    FeatureLogisticBaseline,
    evaluate_baselines,
    extract_features,
)


class FakeGen:
    def __init__(self, X, y_time, y_weather):
        self.X = X
        self.y_time = np.asarray(y_time, dtype=np.float32)
        self.y_weather = np.asarray(y_weather, dtype=np.float32)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self.X, {"time": self.y_time, "weather": self.y_weather}


def _synthetic(seed=0):
    rng = np.random.default_rng(seed)
    n = 12
    X = rng.random((n, 8, 8, 3), dtype=np.float32)
    y_time = np.zeros((n, 3), dtype=np.float32)
    y_weather = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        if i < 3:
            X[i, :, :, :] = 0.2  # clase time 0, weather 0
            y_time[i, 0] = 1
            y_weather[i, 0] = 1
        elif i < 6:
            X[i, :, :, 0] = 0.9  # rojo intenso -> time 1, weather 1
            y_time[i, 1] = 1
            y_weather[i, 1] = 1
        elif i < 9:
            X[i, :, :, :] = 0.8
            y_time[i, 2] = 1
            y_weather[i, 2] = 1
        # últimos 3 sin labels (one-hot cero)
    return X, y_time, y_weather


def test_extract_features_shape_and_names():
    X, _, _ = _synthetic()
    feats = extract_features(X)
    assert feats.shape == (len(X), len(FEATURE_NAMES))
    assert np.all(np.isfinite(feats))


def test_feature_baseline_learns_simple_pattern():
    X, y_time, _ = _synthetic()
    known = y_time.sum(axis=1) > 0
    y = y_time.argmax(axis=1)
    baseline = FeatureLogisticBaseline(3, seed=42).fit(X[known], y[known])
    probs = baseline.predict_proba(X[known])
    assert probs.shape == (len(X[known]), 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs.argmax(axis=1) == y[known]).mean() > 0.8


def test_feature_baseline_single_class_does_not_crash():
    X, _, _ = _synthetic()
    baseline = FeatureLogisticBaseline(3, seed=1).fit(X[:3], np.zeros(3, dtype=int))
    probs = baseline.predict_proba(X[:3])
    assert probs.shape == (3, 3)
    assert np.all(probs[:, 0] == 1.0)


def test_evaluate_baselines_returns_metrics_with_partial_labels():
    X_train, yt_train, yw_train = _synthetic(seed=1)
    X_eval, yt_eval, yw_eval = _synthetic(seed=2)
    train_gen = FakeGen(X_train, yt_train, yw_train)
    eval_gen = FakeGen(X_eval, yt_eval, yw_eval)

    results = evaluate_baselines(train_gen, eval_gen, seed=42)
    assert set(results.keys()) == {"time", "weather"}
    for attr in ("time", "weather"):
        assert "features" in results[attr]
        assert "majority" in results[attr]
        assert results[attr]["features"]["total"] == 9
        assert results[attr]["majority"]["total"] == 9
        assert results[attr]["features"]["support"].keys() == {"day", "evening", "night"} if attr == "time" else {"clear", "cloudy", "partly_cloudy"}
        assert len(results[attr]["features"]["confusion_matrix"]) == 3


def test_evaluate_baselines_handles_attribute_without_labels():
    X, yt, yw = _synthetic()
    empty = np.zeros_like(yt)
    train_gen = FakeGen(X, yt, empty)
    eval_gen = FakeGen(X, yt, empty)
    results = evaluate_baselines(train_gen, eval_gen)
    assert results["weather"]["features"]["total"] == 0
    assert results["weather"]["majority"]["total"] == 0
    assert results["time"]["features"]["total"] == 9
