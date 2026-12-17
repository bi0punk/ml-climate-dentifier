"""Manifest de contrato de un artefacto de modelo.

Cada modelo entrenado lleva un sidecar ``<modelo>.manifest.json`` que declara
qué entrada espera (tamaño, color, rango, ROI), qué salidas produce (nombres y
orden de etiquetas) y metadatos de entrenamiento. La inferencia valida este
contrato al arrancar para evitar cargar un modelo incompatible en silencio.
"""

import json
import os
from datetime import datetime, timezone

from common.preprocessing import resolve_roi

SCHEMA_VERSION = 1
MANIFEST_SUFFIX = ".manifest.json"


def manifest_path(model_path):
    stem, _ = os.path.splitext(model_path)
    return stem + MANIFEST_SUFFIX


def normalize_label(label):
    return str(label).strip().lower().replace("-", "_").replace(" ", "_")


def build_manifest(
    *,
    model_version,
    model_type,
    backbone,
    input_size,
    time_labels,
    weather_labels,
    normalization="none",
    roi=None,
    seed=None,
    created_at=None,
):
    """Construye un manifest con el contrato del modelo."""
    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": model_version,
        "model_type": model_type,
        "backbone": backbone,
        "input_size": input_size,
        "input_shape": [input_size, input_size, 3],
        "input_color": "RGB",
        "input_range": [0.0, 1.0],
        "normalization": normalization,
        "roi": roi,
        "outputs": [
            {
                "name": "time",
                "labels": list(time_labels),
                "activation": "softmax",
            },
            {
                "name": "weather",
                "labels": list(weather_labels),
                "activation": "softmax",
            },
        ],
        "seed": seed,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
    }


def save_manifest(model_path, manifest):
    path = manifest_path(model_path)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)
    return path


def load_manifest(model_path):
    path = manifest_path(model_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _outputs_by_name(manifest):
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list):
        raise ValueError("Manifest inválido: falta la lista 'outputs'")
    by_name = {}
    for spec in outputs:
        if not isinstance(spec, dict) or "name" not in spec or "labels" not in spec:
            raise ValueError("Manifest inválido: cada salida debe tener 'name' y 'labels'")
        by_name[spec["name"]] = spec
    return by_name


def validate_manifest(manifest, config):
    """Valida que el manifest sea compatible con la configuración de inferencia."""
    if not isinstance(manifest, dict):
        raise ValueError("Manifest inválido: se esperaba un objeto JSON")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Manifest incompatible: schema_version={manifest.get('schema_version')!r}, "
            f"se esperaba {SCHEMA_VERSION}"
        )

    model_cfg = config["model"]
    expected_type = model_cfg.get("type", "dual_head")
    if manifest.get("model_type") != expected_type:
        raise ValueError(
            f"Manifest incompatible: model.type={expected_type!r} pero el modelo es "
            f"{manifest.get('model_type')!r}"
        )

    input_size = model_cfg.get("input_size")
    if manifest.get("input_size") != input_size or manifest.get("input_shape") != [input_size, input_size, 3]:
        raise ValueError(
            f"Manifest incompatible: entrada {manifest.get('input_shape')!r} "
            f"no coincide con model.input_size={input_size!r}"
        )

    if manifest.get("input_color") != "RGB" or manifest.get("input_range") != [0.0, 1.0]:
        raise ValueError("Manifest incompatible: el contrato soportado es RGB en [0, 1]")

    expected_roi = resolve_roi(config.get("crop"))
    if manifest.get("roi") != expected_roi:
        raise ValueError(
            f"Manifest incompatible: ROI del modelo={manifest.get('roi')!r} "
            f"vs ROI configurada={expected_roi!r}"
        )

    outputs = _outputs_by_name(manifest)
    labels_cfg = config.get("labels", {})
    expected_labels = {
        "time": [normalize_label(label) for label in labels_cfg.get("time", [])],
        "weather": [normalize_label(label) for label in labels_cfg.get("weather", [])],
    }
    for name in ("time", "weather"):
        if name not in outputs:
            raise ValueError(f"Manifest incompatible: falta la salida {name!r}")
        manifest_labels = [normalize_label(label) for label in outputs[name]["labels"]]
        if manifest_labels != expected_labels[name]:
            raise ValueError(
                f"Manifest incompatible: etiquetas de {name!r} {manifest_labels!r} "
                f"no coinciden con config.labels {expected_labels[name]!r}"
            )

    return manifest
