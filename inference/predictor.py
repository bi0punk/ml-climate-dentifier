import os

import numpy as np

from common.data import decode_labels, preprocess_frame
from common.model_manifest import load_manifest, validate_manifest
from common.preprocessing import resolve_roi


def _normalize_probs(probs):
    arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    total = float(arr.sum())
    if total > 0:
        arr = arr / total
    return arr


class Predictor:
    def __init__(self, config):
        self.config = config
        model_path = config["model"]["path"]
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelo no encontrado: {model_path}")

        self.input_size = config["model"]["input_size"]
        labels = decode_labels(config)
        self.time_labels = labels["time"]
        self.weather_labels = labels["weather"]
        self.smoothing_window = config["inference"]["smoothing_window"]
        self.confidence_threshold = config["inference"]["confidence_threshold"]
        self.model_type = config["model"].get("type", "single_6class")
        self.roi = resolve_roi(config.get("crop"))

        manifest = load_manifest(model_path)
        if manifest is None:
            if not config["model"].get("allow_legacy", False):
                raise ValueError(
                    f"Falta el manifest de contrato para {model_path!r}. "
                    "Usa un modelo entrenado con training.train o habilita "
                    "model.allow_legacy=true explícitamente para modelos legacy."
                )
        else:
            validate_manifest(manifest, config)

        from tensorflow.keras.models import load_model

        self.model = load_model(model_path, compile=False)
        self.time_history = []
        self.weather_history = []

    def reset(self):
        """Reinicia la historia temporal (p. ej. tras reconectar la cámara)."""
        self.time_history.clear()
        self.weather_history.clear()

    def preprocess(self, frame):
        roi = getattr(self, "roi", None)
        return preprocess_frame(frame, self.input_size, roi=roi)[None]

    def _extract_probs(self, frame):
        x = self.preprocess(frame)
        if self.model_type == "dual_head":
            preds = self.model.predict(x, verbose=0)
            time_probs = _normalize_probs(preds[0][0])
            weather_probs = _normalize_probs(preds[1][0])
        else:
            preds = np.asarray(self.model.predict(x, verbose=0), dtype=np.float64).reshape(-1)
            n_time = len(self.time_labels)
            n_weather = len(self.weather_labels)
            if preds.size != n_time + n_weather:
                raise ValueError(
                    f"Salida single_6class con {preds.size} clases; "
                    f"se esperaban {n_time + n_weather} según config.labels"
                )
            time_probs = _normalize_probs(preds[:n_time])
            weather_probs = _normalize_probs(preds[n_time:])

        if time_probs.size != len(self.time_labels) or weather_probs.size != len(self.weather_labels):
            raise ValueError(
                "La forma de salida del modelo no coincide con config.labels: "
                f"time={time_probs.size} vs {len(self.time_labels)}, "
                f"weather={weather_probs.size} vs {len(self.weather_labels)}"
            )
        return time_probs, weather_probs

    @staticmethod
    def _smooth(history, probs, window):
        history.append(probs)
        while len(history) > window:
            history.pop(0)
        return np.mean(np.vstack(history), axis=0)

    @staticmethod
    def _decode(probs, labels, threshold):
        idx = int(np.argmax(probs))
        confidence = float(probs[idx])
        if confidence < threshold:
            return "unknown", confidence * 100.0, "low_confidence"
        return labels[idx], confidence * 100.0, None

    def predict(self, frame):
        time_probs, weather_probs = self._extract_probs(frame)
        window = max(1, int(getattr(self, "smoothing_window", 1)))
        smooth_time = self._smooth(self.time_history, time_probs, window)
        smooth_weather = self._smooth(self.weather_history, weather_probs, window)

        threshold = float(getattr(self, "confidence_threshold", 0.0))
        time_label, time_conf, time_reason = self._decode(smooth_time, self.time_labels, threshold)
        weather_label, weather_conf, weather_reason = self._decode(
            smooth_weather, self.weather_labels, threshold
        )

        return {
            "time_label": time_label,
            "time_confidence": time_conf,
            "time_reason": time_reason,
            "time_abstained": time_reason is not None,
            "weather_label": weather_label,
            "weather_confidence": weather_conf,
            "weather_reason": weather_reason,
            "weather_abstained": weather_reason is not None,
            "time_probs": smooth_time.tolist(),
            "weather_probs": smooth_weather.tolist(),
        }
