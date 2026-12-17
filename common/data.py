"""Decodificación de clases (labels) y helpers de imágenes compartidos.

Unifica la fuente de verdad para labels de tiempo/clima y el preprocesado de
imágenes, de modo que training, inference y scripts no dupliquen lógica.

- Las etiquetas canónicas vienen de ``config.yaml`` (decodificadas de forma
  consistente) y de ``constants`` para el mapeo a directorios del dataset.
"""

import os

import numpy as np

from common.preprocessing import preprocess_frame as preprocess_frame
from common.preprocessing import preprocess_image as preprocess_image
from constants import (
    IMG_SIZE as IMG_SIZE,
)
from constants import (
    TIME_DIR_MAP as TIME_DIR_MAP,
)
from constants import (
    TIME_LABELS as TIME_LABELS,
)
from constants import (
    WEATHER_DIR_MAP as WEATHER_DIR_MAP,
)
from constants import (
    WEATHER_LABELS as WEATHER_LABELS,
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def is_image_file(fname):
    return fname.lower().endswith(IMAGE_EXTENSIONS)


def iter_images(path, limit=None):
    """Itera rutas de imágenes válidas en un directorio.

    Lee el árbol de forma perezosa: si se indica ``limit``, detiene el
    recorrido al alcanzar ese número (evita cargar directorios enormes).
    """
    count = 0
    for fname in os.listdir(path):
        if not is_image_file(fname):
            continue
        yield os.path.join(path, fname)
        count += 1
        if limit is not None and count >= limit:
            return


def image_count(path):
    """Cuenta imágenes dentro de un directorio (0 si no existe)."""
    if not os.path.isdir(path):
        return 0
    return sum(1 for _ in iter_images(path))


def decode_labels(config=None):
    """Decodifica labels de tiempo/clima desde config.yaml con fallback a constants.

    Devuelve un dict con ``time``, ``weather`` (etiquetas) y ``img_size``.
    Usado por predictor y por módulos de entrenamiento que leen config.
    """
    if config is not None:
        labels = config.get("labels", {})
        time_labels = labels.get("time", TIME_LABELS)
        weather_labels = labels.get("weather", WEATHER_LABELS)
        img_size = config.get("model", {}).get("input_size", IMG_SIZE)
    else:
        time_labels, weather_labels, img_size = TIME_LABELS, WEATHER_LABELS, IMG_SIZE

    return {
        "time": time_labels,
        "weather": weather_labels,
        "img_size": img_size,
    }


def onehot(idx, size):
    v = np.zeros(size, dtype=np.float32)
    v[idx] = 1.0
    return v