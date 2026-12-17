"""Augmentación controlada y reproducible para imágenes normalizadas [0, 1].

Por defecto no modifica el brillo global para no corromper la señal de momento
del día; las transformaciones geométricas se aplican con un RNG con semilla.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AugmentConfig:
    horizontal_flip: bool = True
    rotation_deg: float = 15.0
    zoom_range: float = 0.1
    shift_frac: float = 0.05
    brightness_range: tuple | None = None


class ImageAugmenter:
    def __init__(self, config=None, seed=42):
        self.config = config or AugmentConfig()
        self.rng = np.random.default_rng(seed)

    def augment(self, image):
        arr = np.asarray(image, dtype=np.float32).copy()
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Se esperaba imagen HxWx3, recibido {arr.shape}")
        h, w = arr.shape[:2]
        cfg = self.config

        if cfg.horizontal_flip and self.rng.random() < 0.5:
            arr = arr[:, ::-1].copy()

        angle = self.rng.uniform(-cfg.rotation_deg, cfg.rotation_deg) if cfg.rotation_deg > 0 else 0.0
        scale = 1.0 + (self.rng.uniform(-cfg.zoom_range, cfg.zoom_range) if cfg.zoom_range > 0 else 0.0)
        shift_x = self.rng.uniform(-cfg.shift_frac, cfg.shift_frac) * w if cfg.shift_frac > 0 else 0.0
        shift_y = self.rng.uniform(-cfg.shift_frac, cfg.shift_frac) * h if cfg.shift_frac > 0 else 0.0

        if abs(angle) > 1e-3 or abs(scale - 1.0) > 1e-3 or abs(shift_x) > 1e-3 or abs(shift_y) > 1e-3:
            matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            matrix[0, 2] += shift_x
            matrix[1, 2] += shift_y
            arr = cv2.warpAffine(
                arr,
                matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )

        if cfg.brightness_range is not None:
            low, high = cfg.brightness_range
            gain = self.rng.uniform(low, high)
            arr = arr * gain

        return np.clip(arr, 0.0, 1.0).astype(np.float32)
