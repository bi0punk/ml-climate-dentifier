"""Evaluación reproducible con etiquetas parciales, clases ausentes y calibración."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

from common.data import TIME_LABELS, WEATHER_LABELS


def _find_metric(history_dict, output, suffixes):
    for suffix in suffixes:
        key = f"{output}_{suffix}"
        if key in history_dict:
            return key
    return None


def _plot_metric(axes, history_dict, output, title, suffixes):
    key = _find_metric(history_dict, output, suffixes)
    if key is None:
        axes.set_title(f"{title} (sin datos)")
        axes.grid(True)
        return
    axes.plot(history_dict[key], label="Train")
    val_key = f"val_{key}"
    if val_key in history_dict:
        axes.plot(history_dict[val_key], label="Val")
    axes.set_title(title)
    axes.legend()
    axes.grid(True)


def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    history_dict = history.history
    accuracy_suffixes = ("masked_categorical_accuracy", "masked_accuracy", "accuracy")
    loss_suffixes = ("loss",)

    _plot_metric(axes[0, 0], history_dict, "time", "Time Accuracy", accuracy_suffixes)
    _plot_metric(axes[0, 1], history_dict, "weather", "Weather Accuracy", accuracy_suffixes)
    _plot_metric(axes[1, 0], history_dict, "time", "Time Loss", loss_suffixes)
    _plot_metric(axes[1, 1], history_dict, "weather", "Weather Loss", loss_suffixes)

    plt.tight_layout()
    if save_path:
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def _extract_output_probs(preds, n_time=None):
    if isinstance(preds, (list, tuple)):
        return np.asarray(preds[0], dtype=np.float64), np.asarray(preds[1], dtype=np.float64)
    arr = np.asarray(preds, dtype=np.float64)
    if arr.ndim == 2 and n_time is not None and arr.shape[1] == n_time * 2:
        return arr[:, :n_time], arr[:, n_time:]
    raise ValueError("Formato de predicciones no soportado para evaluación dual-head")


def collect_predictions(model, generator):
    """Recolecta etiquetas conocidas, predicciones y probabilidades por atributo."""
    time_true, time_pred, time_probs = [], [], []
    weather_true, weather_pred, weather_probs = [], [], []
    joint_true, joint_pred = [], []
    n_samples = 0

    for i in range(len(generator)):
        batch = generator[i]
        X, y = batch[0], batch[1]
        preds = model.predict(X, verbose=0)
        n_time_classes = np.asarray(y["time"]).shape[1]
        p_time, p_weather = _extract_output_probs(preds, n_time=n_time_classes)
        y_time = np.asarray(y["time"])
        y_weather = np.asarray(y["weather"])

        for j in range(len(X)):
            n_samples += 1
            known_time = bool(np.any(y_time[j] > 0))
            known_weather = bool(np.any(y_weather[j] > 0))
            t_true = int(np.argmax(y_time[j]))
            w_true = int(np.argmax(y_weather[j]))
            t_pred = int(np.argmax(p_time[j]))
            w_pred = int(np.argmax(p_weather[j]))

            if known_time:
                time_true.append(t_true)
                time_pred.append(t_pred)
                time_probs.append(p_time[j].tolist())
            if known_weather:
                weather_true.append(w_true)
                weather_pred.append(w_pred)
                weather_probs.append(p_weather[j].tolist())
            if known_time and known_weather:
                joint_true.append((t_true, w_true))
                joint_pred.append((t_pred, w_pred))

    return {
        "n_samples": n_samples,
        "time": {"y_true": time_true, "y_pred": time_pred, "probs": time_probs},
        "weather": {"y_true": weather_true, "y_pred": weather_pred, "probs": weather_probs},
        "joint": {"y_true": joint_true, "y_pred": joint_pred},
    }


def _safe_div(numerator, denominator, default=0.0):
    return float(numerator) / float(denominator) if denominator else float(default)


def _calibration_metrics(y_true, probs, n_bins=10):
    if len(y_true) == 0:
        return {"brier": 0.0, "ece": 0.0}
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    confidence = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lower, upper = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidence[mask])))
    return {"brier": brier, "ece": float(ece)}


def _threshold_metrics(y_true, y_pred, probs, threshold):
    if len(y_true) == 0:
        return {"threshold": float(threshold), "coverage": 0.0, "error_on_accepted": 0.0, "accepted": 0}
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidence = np.max(np.asarray(probs, dtype=np.float64), axis=1)
    accepted = confidence >= threshold
    accepted_count = int(np.sum(accepted))
    errors = int(np.sum(y_pred[accepted] != y_true[accepted])) if accepted_count else 0
    return {
        "threshold": float(threshold),
        "coverage": _safe_div(accepted_count, len(y_true)),
        "error_on_accepted": _safe_div(errors, accepted_count),
        "accepted": accepted_count,
    }


def compute_classification_metrics(
    y_true,
    y_pred,
    probs,
    labels,
    *,
    threshold=0.0,
    n_bins=10,
):
    """Calcula métricas completas por clase, incluyendo clases con soporte 0."""
    n_classes = len(labels)
    total = len(y_true)
    if total == 0:
        per_class = {
            label: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
            for label in labels
        }
        return {
            "labels": list(labels),
            "total": 0,
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "per_class": per_class,
            "support": {label: 0 for label in labels},
            "confusion_matrix": [[0 for _ in range(n_classes)] for _ in range(n_classes)],
            "brier": 0.0,
            "ece": 0.0,
            "threshold_metrics": {"threshold": float(threshold), "coverage": 0.0, "error_on_accepted": 0.0, "accepted": 0},
        }

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    probs_arr = np.asarray(probs, dtype=np.float64)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(n_classes)))
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    per_class = {}
    recalls_for_ba = []
    f1_values = []
    weighted_f1_num = 0.0
    for idx, label in enumerate(labels):
        tp = float(cm[idx, idx])
        fp = float(predicted[idx] - cm[idx, idx])
        fn = float(support[idx] - cm[idx, idx])
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support[idx]),
        }
        if support[idx] > 0:
            recalls_for_ba.append(recall)
        f1_values.append(f1)
        weighted_f1_num += f1 * float(support[idx])

    calibration = _calibration_metrics(y_true_arr, probs_arr, n_bins=n_bins)
    return {
        "labels": list(labels),
        "total": int(total),
        "accuracy": _safe_div(np.sum(y_true_arr == y_pred_arr), total),
        "balanced_accuracy": float(np.mean(recalls_for_ba)) if recalls_for_ba else 0.0,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "weighted_f1": _safe_div(weighted_f1_num, total),
        "per_class": per_class,
        "support": {label: int(support[idx]) for idx, label in enumerate(labels)},
        "confusion_matrix": cm.astype(int).tolist(),
        "brier": calibration["brier"],
        "ece": calibration["ece"],
        "threshold_metrics": _threshold_metrics(y_true_arr, y_pred_arr, probs_arr, threshold),
    }


def select_threshold(y_true, probs, labels, *, target_coverage=0.85, thresholds=None):
    """Selecciona umbral en validation minimizando error con coverage >= objetivo."""
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    if len(y_true) == 0:
        raise ValueError("No hay etiquetas para seleccionar umbral")
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    probs_arr = np.asarray(probs, dtype=np.float64)
    y_pred_arr = np.argmax(probs_arr, axis=1)
    candidates = []
    for threshold in thresholds:
        metrics = _threshold_metrics(y_true_arr, y_pred_arr, probs_arr, threshold)
        candidates.append(metrics)
    feasible = [m for m in candidates if m["coverage"] >= target_coverage]
    if not feasible:
        feasible = candidates
    feasible.sort(key=lambda m: (m["error_on_accepted"], -m["threshold"]))
    selected = dict(feasible[0])
    selected["target_coverage"] = float(target_coverage)
    selected["candidates"] = candidates
    selected.pop("accepted", None)
    return selected


def _save_confusion_matrix(cm, labels, title, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    model,
    test_gen,
    *,
    labels_by_attribute=None,
    threshold=0.0,
    output_dir=None,
    save_plots=True,
    verbose=True,
):
    """Evalúa un modelo y devuelve métricas por atributo más exactitud conjunta."""
    labels_by_attribute = labels_by_attribute or {"time": TIME_LABELS, "weather": WEATHER_LABELS}
    collected = collect_predictions(model, test_gen)

    results = {
        "n_samples": collected["n_samples"],
        "threshold": float(threshold),
        "time": compute_classification_metrics(
            collected["time"]["y_true"],
            collected["time"]["y_pred"],
            collected["time"]["probs"],
            labels_by_attribute["time"],
            threshold=threshold,
        ),
        "weather": compute_classification_metrics(
            collected["weather"]["y_true"],
            collected["weather"]["y_pred"],
            collected["weather"]["probs"],
            labels_by_attribute["weather"],
            threshold=threshold,
        ),
    }

    joint_true = collected["joint"]["y_true"]
    joint_pred = collected["joint"]["y_pred"]
    joint_correct = sum(1 for t, p in zip(joint_true, joint_pred, strict=True) if t == p)
    results["joint"] = {
        "support": len(joint_true),
        "accuracy": _safe_div(joint_correct, len(joint_true)),
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, sort_keys=True)
            f.write("\n")
        if save_plots:
            _save_confusion_matrix(
                np.asarray(results["time"]["confusion_matrix"]),
                labels_by_attribute["time"],
                "Time Confusion Matrix",
                os.path.join(output_dir, "confusion_matrix_time.png"),
            )
            _save_confusion_matrix(
                np.asarray(results["weather"]["confusion_matrix"]),
                labels_by_attribute["weather"],
                "Weather Confusion Matrix",
                os.path.join(output_dir, "confusion_matrix_weather.png"),
            )

    if verbose:
        for attr in ("time", "weather"):
            m = results[attr]
            print(f"\n[{attr}] total={m['total']} acc={m['accuracy']:.3f} "
                  f"macro_f1={m['macro_f1']:.3f} bal_acc={m['balanced_accuracy']:.3f} "
                  f"brier={m['brier']:.3f} ece={m['ece']:.3f}")
            for label in m["labels"]:
                pc = m["per_class"][label]
                print(f"  {label:14s} support={pc['support']:4d} "
                      f"precision={pc['precision']:.3f} recall={pc['recall']:.3f} f1={pc['f1']:.3f}")
        print(f"\n[joint] support={results['joint']['support']} accuracy={results['joint']['accuracy']:.3f}")

    return results
