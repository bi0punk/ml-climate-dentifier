"""Exportación de un run a SavedModel y, si es posible, TFLite CPU."""

import json
import os

import tensorflow as tf
from tensorflow.keras.models import load_model


def export_run(run_dir):
    """Exporta ``<run_dir>/model.keras`` a ``<run_dir>/export/``."""
    model_path = os.path.join(run_dir, "model.keras")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")

    export_dir = os.path.join(run_dir, "export")
    os.makedirs(export_dir, exist_ok=True)
    model = load_model(model_path, compile=False)

    saved_model_dir = os.path.join(export_dir, "saved_model")
    model.export(saved_model_dir)

    result = {
        "model_path": model_path,
        "saved_model": saved_model_dir,
        "tflite": None,
        "tflite_error": "",
    }
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_path = os.path.join(export_dir, "model.tflite")
        with open(tflite_path, "wb") as f:
            f.write(converter.convert())
        result["tflite"] = tflite_path
    except Exception as exc:  # conversión opcional
        result["tflite_error"] = str(exc)

    with open(os.path.join(export_dir, "export_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    return result
