import os
import tempfile

import cv2
import numpy as np
import pytest
from PIL import Image

from common.preprocessing import (
    apply_roi,
    bgr_to_rgb,
    preprocess_frame,
    preprocess_image,
    resolve_roi,
)


def _gradient_rgb(height=120, width=160):
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    r = np.tile(x, (height, 1))
    g = np.tile(y[:, None], (1, width))
    b = np.full((height, width), 127, dtype=np.uint8)
    return np.dstack([r, g, b])


def test_offline_and_live_preprocessing_match():
    rgb = _gradient_rgb()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sample.png")
        Image.fromarray(rgb).save(path)
        offline = preprocess_image(path, img_size=64)
        live = preprocess_frame(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), img_size=64)
    assert offline.shape == (64, 64, 3)
    assert offline.dtype == np.float32
    assert np.allclose(offline, live)


def test_bgr_to_rgb_preserves_channel_order():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    converted = bgr_to_rgb(bgr)
    assert converted[0, 0].tolist() == [255, 0, 0]


def test_preprocess_frame_accepts_grayscale():
    frame = np.full((40, 60), 100, dtype=np.uint8)
    out = preprocess_frame(frame, img_size=32)
    assert out.shape == (32, 32, 3)
    assert np.allclose(out[:, :, 0], out[:, :, 1])


def test_roi_bottom_half_applied_consistently():
    rgb = np.zeros((100, 80, 3), dtype=np.uint8)
    rgb[:50, :, :] = 255  # top white
    cropped = apply_roi(rgb, "bottom_half")
    assert cropped.shape == (50, 80, 3)
    assert cropped.max() == 0

    out = preprocess_frame(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), img_size=20, roi="bottom_half")
    assert out.shape == (20, 20, 3)
    assert float(out.max()) == 0.0


def test_resolve_roi():
    assert resolve_roi(None) is None
    assert resolve_roi({"enabled": False, "region": "bottom_half"}) is None
    assert resolve_roi({"enabled": True, "region": "bottom_half"}) == "bottom_half"
    with pytest.raises(ValueError):
        resolve_roi({"enabled": True, "region": "top_half"})
