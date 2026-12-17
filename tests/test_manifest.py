import os
import tempfile

import pytest

from common.config import load_config
from common.model_manifest import (
    build_manifest,
    load_manifest,
    manifest_path,
    save_manifest,
    validate_manifest,
)


def _manifest(**overrides):
    kwargs = {
        "model_version": "20261217_120000",
        "model_type": "dual_head",
        "backbone": "cnn",
        "input_size": 150,
        "time_labels": ["day", "evening", "night"],
        "weather_labels": ["clear", "cloudy", "partly_cloudy"],
        "normalization": "none",
        "roi": "bottom_half",
        "seed": 42,
    }
    kwargs.update(overrides)
    return build_manifest(**kwargs)


def test_manifest_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "model.keras")
        manifest = _manifest()
        path = save_manifest(model_path, manifest)
        assert path == manifest_path(model_path)
        assert load_manifest(model_path) == manifest
        assert load_manifest(os.path.join(tmp, "missing.keras")) is None


def test_manifest_validates_against_config():
    cfg = load_config()
    cfg["camera"]["url"] = "rtsp://cam/stream"
    cfg["model"]["path"] = "models/model.keras"
    manifest = _manifest()
    assert validate_manifest(manifest, cfg) is manifest


def test_manifest_rejects_label_mismatch():
    cfg = load_config()
    cfg["labels"]["weather"] = ["Clear", "Cloudy", "Rain"]
    with pytest.raises(ValueError, match="etiquetas"):
        validate_manifest(_manifest(), cfg)


def test_manifest_rejects_input_size_mismatch():
    cfg = load_config()
    cfg["model"]["input_size"] = 224
    with pytest.raises(ValueError, match="entrada"):
        validate_manifest(_manifest(), cfg)


def test_manifest_rejects_roi_mismatch():
    cfg = load_config()
    cfg["crop"]["enabled"] = False
    with pytest.raises(ValueError, match="ROI"):
        validate_manifest(_manifest(), cfg)


def test_manifest_rejects_wrong_schema_version():
    manifest = _manifest()
    manifest["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        validate_manifest(manifest, load_config())
