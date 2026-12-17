"""Baselines deterministas de features simples para comparar contra las CNN."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.data import TIME_LABELS, WEATHER_LABELS
from training.evaluate import compute_classification_metrics

FEATURE_NAMES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "mean_luma",
    "std_luma",
    "blue_ratio",
    "saturation",
    "texture",
]


def extract_features(X):
    """Extrae features globales de un batch Normalizado HxWx3 en [0, 1]."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Se esperaba batch NxHxWx3, recibido {arr.shape}")
    r = arr[:, :, :, 0]
    g = arr[:, :, :, 1]
    b = arr[:, :, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    mean_r = r.mean(axis=(1, 2))
    mean_g = g.mean(axis=(1, 2))
    mean_b = b.mean(axis=(1, 2))
    mean_luma = luma.mean(axis=(1, 2))
    std_luma = luma.std(axis=(1, 2))
    blue_ratio = (mean_b + 1e-6) / (mean_r + mean_g + mean_b + 3e-6)
    max_c = arr.max(axis=-1)
    min_c = arr.min(axis=-1)
    saturation = ((max_c - min_c) / (max_c + 1e-6)).mean(axis=(1, 2))
    # Textura simple: diferencia absoluta media horizontal en luminancia
    if luma.shape[2] > 1:
        texture = np.abs(np.diff(luma, axis=2)).mean(axis=(1, 2))
    else:
        texture = np.zeros_like(mean_luma)
    return np.stack(
        [mean_r, mean_g, mean_b, mean_luma, std_luma, blue_ratio, saturation, texture],
        axis=1,
    ).astype(np.float32)


class FeatureLogisticBaseline:
    """Regresión logística sobre features de color/brillo/textura."""

    def __init__(self, n_classes, seed=42):
        self.n_classes = n_classes
        self.seed = seed
        self.model = None
        self.constant_class = None

    def fit(self, X, y):
        features = extract_features(X)
        y = np.asarray(y, dtype=np.int64)
        if len(y) == 0:
            raise ValueError("No hay etiquetas conocidas para entrenar baseline")
        unique = np.unique(y)
        if len(unique) < 2:
            self.constant_class = int(unique[0])
            return self
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=self.seed),
        )
        self.model.fit(features, y)
        return self

    def predict_proba(self, X):
        features = extract_features(X)
        if self.model is None:
            probs = np.full((len(features), self.n_classes), 1.0 / self.n_classes, dtype=np.float64)
            if self.constant_class is not None:
                probs[:] = 0.0
                probs[:, self.constant_class] = 1.0
            return probs
        raw = self.model.predict_proba(features)
        classes = self.model.classes_
        probs = np.zeros((len(features), self.n_classes), dtype=np.float64)
        for col, cls in enumerate(classes):
            probs[:, int(cls)] = raw[:, col]
        return probs


def _collect_generator(generator):
    X_batches, y_time_batches, y_weather_batches = [], [], []
    for i in range(len(generator)):
        batch = generator[i]
        X, y = batch[0], batch[1]
        X_batches.append(np.asarray(X, dtype=np.float32))
        y_time_batches.append(np.asarray(y["time"]))
        y_weather_batches.append(np.asarray(y["weather"]))
    if not X_batches:
        raise ValueError("Generador vacío")
    return (
        np.concatenate(X_batches, axis=0),
        np.concatenate(y_time_batches, axis=0),
        np.concatenate(y_weather_batches, axis=0),
    )


def _known_arrays(one_hot):
    known = np.any(one_hot > 0, axis=1)
    labels = np.argmax(one_hot, axis=1)
    return known, labels


def _metrics_for(preds, y_onehot, labels, threshold):
    known, y_true = _known_arrays(y_onehot)
    if not np.any(known):
        return compute_classification_metrics([], [], [], labels, threshold=threshold)
    return compute_classification_metrics(
        y_true[known].tolist(),
        np.argmax(preds[known], axis=1).tolist(),
        preds[known].tolist(),
        labels,
        threshold=threshold,
    )


def _majority_metrics(train_onehot, eval_onehot, labels, threshold):
    known_train, y_train = _known_arrays(train_onehot)
    if not np.any(known_train):
        return compute_classification_metrics([], [], [], labels, threshold=threshold)
    majority = int(np.bincount(y_train[known_train], minlength=len(labels)).argmax())
    n_eval = len(eval_onehot)
    preds = np.zeros((n_eval, len(labels)), dtype=np.float64)
    preds[:, majority] = 1.0
    return _metrics_for(preds, eval_onehot, labels, threshold)


def evaluate_baselines(
    train_gen,
    eval_gen,
    *,
    labels_by_attribute=None,
    seed=42,
    threshold=0.0,
):
    """Entrena y evalúa baselines deterministas sobre el mismo split."""
    labels_by_attribute = labels_by_attribute or {"time": TIME_LABELS, "weather": WEATHER_LABELS}
    X_train, y_time_train, y_weather_train = _collect_generator(train_gen)
    X_eval, y_time_eval, y_weather_eval = _collect_generator(eval_gen)

    results = {}
    for attr, train_onehot, eval_onehot in (
        ("time", y_time_train, y_time_eval),
        ("weather", y_weather_train, y_weather_eval),
    ):
        labels = labels_by_attribute[attr]
        known_train, y_train = _known_arrays(train_onehot)
        if np.any(known_train):
            model = FeatureLogisticBaseline(len(labels), seed=seed).fit(X_train[known_train], y_train[known_train])
            preds = model.predict_proba(X_eval)
        else:
            model = FeatureLogisticBaseline(len(labels), seed=seed)
            preds = model.predict_proba(X_eval)
        results[attr] = {
            "features": _metrics_for(preds, eval_onehot, labels, threshold),
            "majority": _majority_metrics(train_onehot, eval_onehot, labels, threshold),
            "feature_names": list(FEATURE_NAMES),
        }
    return results
