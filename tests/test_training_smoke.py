import os
import tempfile

import numpy as np
from PIL import Image

from common.config import load_config
from common.model_manifest import build_manifest, save_manifest
from inference.predictor import Predictor
from training.dataset import create_splits
from training.model import compile_model, get_model


def _make_tiny_dataset(root):
    for name, color in (("day", (200, 100, 50)), ("clear", (50, 100, 200))):
        os.makedirs(os.path.join(root, name), exist_ok=True)
        for i in range(4):
            img = np.full((64, 64, 3), color, dtype=np.uint8)
            Image.fromarray(img).save(os.path.join(root, name, f"{i}.png"))


def _config_for_model(model_path):
    cfg = load_config()
    cfg["model"]["path"] = model_path
    cfg["model"]["type"] = "dual_head"
    cfg["model"]["input_size"] = 32
    cfg["model"]["allow_legacy"] = False
    cfg["crop"]["enabled"] = False
    cfg["inference"]["smoothing_window"] = 1
    cfg["inference"]["confidence_threshold"] = 0.0
    return cfg


def test_train_save_load_smoke():
    from tensorflow.keras.models import load_model

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = os.path.join(tmp, "dataset")
        _make_tiny_dataset(data_dir)
        train_gen, val_gen, _ = create_splits(data_dir, batch_size=4, img_size=32, roi=None)
        model = compile_model(get_model("cnn", (32, 32, 3)))
        history = model.fit(train_gen, validation_data=val_gen, epochs=1, verbose=0)
        assert "time_loss" in history.history
        assert "weather_loss" in history.history

        model_path = os.path.join(tmp, "model.keras")
        model.save(model_path)
        loaded = load_model(model_path, compile=False)
        x = np.random.rand(1, 32, 32, 3).astype(np.float32)
        expected = model.predict(x, verbose=0)
        actual = loaded.predict(x, verbose=0)
        for expected_out, actual_out in zip(expected, actual, strict=True):
            assert np.allclose(expected_out, actual_out, atol=1e-5)

        manifest = build_manifest(
            model_version="test",
            model_type="dual_head",
            backbone="cnn",
            input_size=32,
            time_labels=["day", "evening", "night"],
            weather_labels=["clear", "cloudy", "partly_cloudy"],
            roi=None,
        )
        save_manifest(model_path, manifest)

        predictor = Predictor(_config_for_model(model_path))
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        result = predictor.predict(frame)
        assert result["time_label"] in {"Day", "Evening", "Night", "unknown"}
        assert result["weather_label"] in {"Clear", "Cloudy", "Partly Cloudy", "unknown"}
        assert abs(sum(result["time_probs"]) - 1.0) < 1e-6
        assert abs(sum(result["weather_probs"]) - 1.0) < 1e-6


def test_predictor_rejects_model_without_manifest():
    import pytest

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "model.keras")
        model = compile_model(get_model("cnn", (32, 32, 3)))
        model.save(model_path)
        cfg = _config_for_model(model_path)
        with pytest.raises(ValueError, match="manifest"):
            Predictor(cfg)

        cfg["model"]["allow_legacy"] = True
        predictor = Predictor(cfg)
        assert predictor.model is not None
