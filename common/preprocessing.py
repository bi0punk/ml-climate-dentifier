"""Contrato único de preprocesado para entrenamiento (offline) e inferencia (vivo).

Ambas rutas producen un tensor RGB en ``[0, 1]`` con el mismo recorte (ROI) y
redimensionado, evitando la divergencia histórica entre Pillow (RGB) y OpenCV
(BGR) o entre aplicar ROI solo en inferencia.
"""

import cv2
import numpy as np
from PIL import Image

from constants import IMG_SIZE

VALID_ROI_REGIONS = ("bottom_half",)


def resolve_roi(crop_config):
    """Devuelve la región ROI activa (o ``None``) a partir de ``config['crop']``."""
    if not isinstance(crop_config, dict) or not crop_config.get("enabled"):
        return None
    region = crop_config.get("region", "bottom_half")
    if region not in VALID_ROI_REGIONS:
        raise ValueError(f"Región de recorte no soportada: {region!r}")
    return region


def apply_roi(image, roi=None):
    """Aplica la ROI configurada a una imagen HxWxC."""
    if roi is None:
        return image
    if roi == "bottom_half":
        height = image.shape[0]
        return image[height // 2 :, :]
    raise ValueError(f"Región de recorte no soportada: {roi!r}")


def load_rgb(path):
    """Carga una imagen de disco como arreglo RGB uint8."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def bgr_to_rgb(frame):
    """Convierte un frame OpenCV BGR/BGRA/escala de grises a RGB uint8."""
    if frame is None:
        raise ValueError("El frame no puede ser None")
    arr = np.asarray(frame)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3:
        raise ValueError(f"Frame con dimensiones no soportadas: {arr.shape}")
    channels = arr.shape[2]
    if channels == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    if channels == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Frame con número de canales no soportado: {channels}")


def resize_square(rgb, img_size):
    """Redimensiona a ``img_size x img_size`` con interpolación lineal común."""
    if rgb.shape[0] == img_size and rgb.shape[1] == img_size:
        return rgb
    return cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)


def preprocess_array(rgb, img_size=IMG_SIZE, roi=None):
    """Aplica ROI, resize y normalización a ``[0, 1]`` float32."""
    rgb = apply_roi(rgb, roi)
    rgb = resize_square(rgb, img_size)
    return rgb.astype(np.float32) / 255.0


def preprocess_image(path, img_size=IMG_SIZE, roi=None):
    """Carga una imagen de disco y la preprocesa para el modelo."""
    return preprocess_array(load_rgb(path), img_size=img_size, roi=roi)


def preprocess_frame(frame, img_size=IMG_SIZE, roi=None):
    """Preprocesa un frame BGR de OpenCV para el modelo."""
    return preprocess_array(bgr_to_rgb(frame), img_size=img_size, roi=roi)
