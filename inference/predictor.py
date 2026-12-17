import os

import numpy as np
from tensorflow.keras.models import load_model

from common.data import decode_labels, preprocess_frame
from common.model_manifest import load_manifest, validate_manifest
from common.preprocessing import resolve_roi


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

        self.model = load_model(model_path, compile=False)

        self.time_history = []
        self.weather_history = []

    def preprocess(self, frame):
        roi = getattr(self, "roi", None)
        return preprocess_frame(frame, self.input_size, roi=roi)[None]

    def predict(self, frame):
        x = self.preprocess(frame)

        if self.model_type == "dual_head":
            preds = self.model.predict(x, verbose=0)
            time_probs = preds[0][0]
            weather_probs = preds[1][0]
        else:
            preds = self.model.predict(x, verbose=0)[0]
            time_probs = preds[:3]
            weather_probs = preds[3:]

        time_idx = int(np.argmax(time_probs))
        weather_idx = int(np.argmax(weather_probs))
        time_conf = float(np.max(time_probs))
        weather_conf = float(np.max(weather_probs))

        self.time_history.append(time_idx)
        self.weather_history.append(weather_idx)

        if len(self.time_history) > self.smoothing_window:
            self.time_history.pop(0)
        if len(self.weather_history) > self.smoothing_window:
            self.weather_history.pop(0)

        smoothed_time = max(set(self.time_history), key=self.time_history.count)
        smoothed_weather = max(set(self.weather_history), key=self.weather_history.count)

        result = {
            "time_label": self.time_labels[smoothed_time],
            "time_confidence": time_conf * 100,
            "weather_label": self.weather_labels[smoothed_weather],
            "weather_confidence": weather_conf * 100,
            "time_probs": time_probs.tolist(),
            "weather_probs": weather_probs.tolist(),
        }
        return result