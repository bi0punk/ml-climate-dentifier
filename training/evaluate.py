import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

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
    _, axes = plt.subplots(2, 2, figsize=(12, 10))
    history_dict = history.history
    accuracy_suffixes = ("masked_categorical_accuracy", "masked_accuracy", "accuracy")
    loss_suffixes = ("loss",)

    _plot_metric(axes[0, 0], history_dict, "time", "Time Accuracy", accuracy_suffixes)
    _plot_metric(axes[0, 1], history_dict, "weather", "Weather Accuracy", accuracy_suffixes)
    _plot_metric(axes[1, 0], history_dict, "time", "Time Loss", loss_suffixes)
    _plot_metric(axes[1, 1], history_dict, "weather", "Weather Loss", loss_suffixes)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def evaluate_model(model, test_gen):
    y_true_time = []
    y_pred_time = []
    y_true_weather = []
    y_pred_weather = []

    for i in range(len(test_gen)):
        result = test_gen[i]
        X, y = result[0], result[1]
        preds = model.predict(X, verbose=0)
        pred_time = np.argmax(preds[0], axis=1)
        pred_weather = np.argmax(preds[1], axis=1)
        true_time = np.argmax(y["time"], axis=1)
        true_weather = np.argmax(y["weather"], axis=1)

        # Only count labels that are known
        for j in range(len(true_time)):
            if np.any(y["time"][j] > 0):
                y_true_time.append(true_time[j])
                y_pred_time.append(pred_time[j])
            if np.any(y["weather"][j] > 0):
                y_true_weather.append(true_weather[j])
                y_pred_weather.append(pred_weather[j])

    results = {}

    if y_true_time:
        print("\n" + "=" * 50)
        print("Time Classification Report")
        print("=" * 50)
        results["time_report"] = classification_report(
            y_true_time, y_pred_time, target_names=TIME_LABELS, output_dict=True, zero_division=0
        )
        print(classification_report(y_true_time, y_pred_time, target_names=TIME_LABELS, zero_division=0))

        cm = confusion_matrix(y_true_time, y_pred_time)
        _, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=TIME_LABELS, yticklabels=TIME_LABELS, ax=ax)
        ax.set_title("Time Confusion Matrix")
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")
        plt.tight_layout()
        plt.show()

    if y_true_weather:
        print("\n" + "=" * 50)
        print("Weather Classification Report")
        print("=" * 50)
        results["weather_report"] = classification_report(
            y_true_weather, y_pred_weather, target_names=WEATHER_LABELS, output_dict=True, zero_division=0
        )
        print(classification_report(y_true_weather, y_pred_weather, target_names=WEATHER_LABELS, zero_division=0))

        cm = confusion_matrix(y_true_weather, y_pred_weather)
        _, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=WEATHER_LABELS, yticklabels=WEATHER_LABELS, ax=ax)
        ax.set_title("Weather Confusion Matrix")
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")
        plt.tight_layout()
        plt.show()

    return results
