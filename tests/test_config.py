import os
import tempfile

import pytest
import yaml

from common.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    load_config,
    validate_config,
    validate_runtime_config,
)


def test_default_config_exists():
    assert os.path.exists(DEFAULT_CONFIG_PATH), f"Config not found: {DEFAULT_CONFIG_PATH}"


def test_load_default_config(monkeypatch):
    for var in ("IP_CAMERA_URL", "RTSP_URL", "RTSP_USER", "RTSP_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config()
    assert "camera" in cfg
    assert "model" in cfg
    assert "inference" in cfg
    assert "display" in cfg
    assert "record" in cfg
    assert "labels" in cfg

    assert cfg["camera"]["url"] == "${RTSP_URL}"
    assert cfg["model"]["input_size"] == 150
    assert cfg["inference"]["frame_skip"] == 5
    assert cfg["labels"]["time"] == ["Day", "Evening", "Night"]
    assert cfg["labels"]["weather"] == ["Clear", "Cloudy", "Partly Cloudy"]


def test_env_override(monkeypatch):
    monkeypatch.setenv("IP_CAMERA_URL", "rtsp://test:8554/stream")
    monkeypatch.setenv("MODEL_PATH", "models/test.h5")
    cfg = load_config()
    assert cfg["camera"]["url"] == "rtsp://test:8554/stream"
    assert cfg["model"]["path"] == "models/test.h5"


def test_rtsp_url_override(monkeypatch):
    monkeypatch.delenv("IP_CAMERA_URL", raising=False)
    monkeypatch.delenv("RTSP_USER", raising=False)
    monkeypatch.delenv("RTSP_PASSWORD", raising=False)
    monkeypatch.setenv("RTSP_URL", "rtsp://cam.local:554/stream")
    cfg = load_config()
    assert cfg["camera"]["url"] == "rtsp://cam.local:554/stream"


def test_rtsp_credentials_are_composed(monkeypatch):
    monkeypatch.delenv("IP_CAMERA_URL", raising=False)
    monkeypatch.setenv("RTSP_URL", "rtsp://cam.local:554/stream")
    monkeypatch.setenv("RTSP_USER", "admin")
    monkeypatch.setenv("RTSP_PASSWORD", "p@ss word")
    cfg = load_config()
    assert cfg["camera"]["url"] == "rtsp://admin:p%40ss%20word@cam.local:554/stream"


def test_env_override_precedence_over_yaml(monkeypatch):
    data = {
        "camera": {"url": "http://yaml:81/stream"},
        "model": {"path": "models/yaml.h5", "input_size": 224},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        path = f.name
    try:
        monkeypatch.setenv("IP_CAMERA_URL", "rtsp://env:554/x")
        monkeypatch.setenv("MODEL_PATH", "models/env.h5")
        cfg = load_config(path)
        assert cfg["camera"]["url"] == "rtsp://env:554/x"
        assert cfg["model"]["path"] == "models/env.h5"
        assert cfg["model"]["input_size"] == 224
    finally:
        os.unlink(path)


def test_load_custom_config():
    data = {
        "camera": {"url": "http://custom:81/stream"},
        "model": {"path": "models/custom.h5", "input_size": 224},
        "inference": {"frame_skip": 10, "smoothing_window": 3, "confidence_threshold": 0.5},
        "display": {"width": 1280, "height": 720},
        "record": {"enabled": True, "output_path": "test.avi"},
        "labels": {"time": ["Day", "Night"], "weather": ["Clear", "Rain"]},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        cfg = load_config(f.name)
    os.unlink(f.name)

    assert cfg["camera"]["url"] == "http://custom:81/stream"
    assert cfg["model"]["input_size"] == 224
    assert cfg["inference"]["frame_skip"] == 10


def test_load_config_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")


def _write_yaml(tmpdir, name, content):
    path = os.path.join(tmpdir, name)
    with open(path, "w") as f:
        f.write(content)
    return path


def test_load_config_empty_yaml_raises():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_yaml(tmp, "empty.yaml", "")
        with pytest.raises(ConfigError, match="vacío"):
            load_config(path)


def test_load_config_non_mapping_yaml_raises():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_yaml(tmp, "list.yaml", "- a\n- b\n")
        with pytest.raises(ConfigError, match="mapeo"):
            load_config(path)


def test_validate_config_rejects_bad_values():
    cfg = load_config()
    cfg["inference"]["frame_skip"] = 0
    with pytest.raises(ConfigError, match="frame_skip"):
        validate_config(cfg)

    cfg = load_config()
    cfg["inference"]["smoothing_window"] = 0
    with pytest.raises(ConfigError, match="smoothing_window"):
        validate_config(cfg)

    cfg = load_config()
    cfg["inference"]["confidence_threshold"] = 1.5
    with pytest.raises(ConfigError, match="confidence_threshold"):
        validate_config(cfg)

    cfg = load_config()
    cfg["camera"]["transport"] = "carrier-pigeon"
    with pytest.raises(ConfigError, match="transport"):
        validate_config(cfg)

    cfg = load_config()
    cfg["labels"]["time"] = ["day", "Day"]
    with pytest.raises(ConfigError, match="duplicadas"):
        validate_config(cfg)

    cfg = load_config()
    cfg["camera"]["width"] = "640"
    with pytest.raises(ConfigError, match="width"):
        validate_config(cfg)


def test_validate_runtime_config_requires_resolved_url(monkeypatch):
    monkeypatch.delenv("IP_CAMERA_URL", raising=False)
    monkeypatch.delenv("RTSP_URL", raising=False)
    cfg = load_config()
    with pytest.raises(ConfigError, match="RTSP_URL"):
        validate_runtime_config(cfg)

    cfg["camera"]["url"] = "rtsp://cam.local/stream"
    cfg["model"]["path"] = "models/model.keras"
    assert validate_runtime_config(cfg) is cfg


def test_partial_custom_config_gets_defaults():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_yaml(tmp, "partial.yaml", "camera:\n  url: http://cam/stream\n")
        cfg = load_config(path)
        assert cfg["camera"]["url"] == "http://cam/stream"
        assert cfg["camera"]["width"] == 640
        assert cfg["inference"]["frame_skip"] == 5


def test_delegation_from_inference_config():
    """inference.config debe re-exportar el cargador compartido."""
    from inference import config as inference_config

    assert inference_config.load_config is load_config
    assert inference_config.DEFAULT_CONFIG_PATH == DEFAULT_CONFIG_PATH