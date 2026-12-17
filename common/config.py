"""Carga y validación compartida de configuración (config.yaml) y entorno."""

import copy
import os
from urllib.parse import quote

import yaml
from dotenv import load_dotenv

load_dotenv()

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")


class ConfigError(ValueError):
    """Error de configuración con mensaje accionable."""


def _camera_url_from_env():
    """Construye la URL de cámara desde variables de entorno.

    Prioridad: ``IP_CAMERA_URL`` > ``RTSP_URL``. Si la URL no trae credenciales y
    existen ``RTSP_USER``/``RTSP_PASSWORD``, se insertan en la URL.
    """
    url = os.getenv("IP_CAMERA_URL") or os.getenv("RTSP_URL")
    if not url:
        return None

    url = os.path.expandvars(url)
    user = os.getenv("RTSP_USER", "")
    password = os.getenv("RTSP_PASSWORD", "")
    if not os.getenv("IP_CAMERA_URL") and user and password and "@" not in url.split("://", 1)[-1]:
        scheme, separator, rest = url.partition("://")
        if separator:
            url = f"{scheme}://{quote(user, safe='')}:{quote(password, safe='')}@{rest}"
    return url


def _read_yaml(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ConfigError(f"El archivo de configuración está vacío: {path}")
    if not isinstance(data, dict):
        raise ConfigError(f"El archivo de configuración debe ser un mapeo YAML: {path}")
    return data


def _deep_merge(base, override):
    if isinstance(base, dict) and isinstance(override, dict):
        merged = {k: copy.deepcopy(v) for k, v in base.items()}
        for k, v in override.items():
            if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
                merged[k] = _deep_merge(merged[k], v)
            else:
                merged[k] = copy.deepcopy(v)
        return merged
    return copy.deepcopy(override)


def _mapping(cfg, key):
    value = cfg.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"'{key}' debe ser un mapeo YAML")
    return value


def _positive_int(value, path, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{path}' debe ser un entero positivo")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ConfigError(f"'{path}' debe ser >= {minimum} (valor actual: {value})")
    return value


def _positive_number(value, path, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{path}' debe ser un número")
    minimum = 0.0 if allow_zero else 0.0
    if allow_zero:
        if value < minimum:
            raise ConfigError(f"'{path}' debe ser >= 0 (valor actual: {value})")
    elif value <= 0:
        raise ConfigError(f"'{path}' debe ser > 0 (valor actual: {value})")
    return float(value)


def _boolean(value, path):
    if not isinstance(value, bool):
        raise ConfigError(f"'{path}' debe ser booleano (true/false)")
    return value


def _string(value, path, allow_empty=False):
    if not isinstance(value, str):
        raise ConfigError(f"'{path}' debe ser texto")
    if not allow_empty and not value.strip():
        raise ConfigError(f"'{path}' no puede estar vacío")
    return value


def _string_list(value, path, min_items=2):
    if not isinstance(value, list) or len(value) < min_items:
        raise ConfigError(f"'{path}' debe ser una lista con al menos {min_items} elementos")
    cleaned = []
    seen = set()
    for item in value:
        _string(item, path)
        key = item.strip().lower()
        if key in seen:
            raise ConfigError(f"'{path}' contiene etiquetas duplicadas: {item!r}")
        seen.add(key)
        cleaned.append(item)
    return cleaned


def validate_config(cfg):
    """Valida tipos, rangos y coherencia de la configuración.

    Lanza ``ConfigError`` con una ruta de campo accionable ante cualquier error.
    ``camera.url`` puede quedar como placeholder en esta fase; para arrancar el
    runtime usar :func:`validate_runtime_config`.
    """
    if not isinstance(cfg, dict):
        raise ConfigError("La configuración debe ser un mapeo YAML")

    camera = _mapping(cfg, "camera")
    _string(camera.get("url"), "camera.url", allow_empty=True)
    for key in ("width", "height", "fps", "buffer_size"):
        if key in camera:
            _positive_int(camera[key], f"camera.{key}")
    transport = camera.get("transport", "tcp")
    if transport not in ("tcp", "udp"):
        raise ConfigError("'camera.transport' debe ser 'tcp' o 'udp'")
    if "reconnect_delay" in camera:
        _positive_number(camera["reconnect_delay"], "camera.reconnect_delay")
    if "max_reconnect_delay" in camera:
        _positive_number(camera["max_reconnect_delay"], "camera.max_reconnect_delay")
    if (
        "reconnect_delay" in camera
        and "max_reconnect_delay" in camera
        and camera["max_reconnect_delay"] < camera["reconnect_delay"]
    ):
        raise ConfigError("'camera.max_reconnect_delay' debe ser >= 'camera.reconnect_delay'")

    crop = _mapping(cfg, "crop")
    if "enabled" in crop:
        _boolean(crop["enabled"], "crop.enabled")
    region = crop.get("region", "bottom_half")
    if region not in ("bottom_half",):
        raise ConfigError("'crop.region' debe ser 'bottom_half'")

    model = _mapping(cfg, "model")
    _string(model.get("path"), "model.path", allow_empty=True)
    if "input_size" in model:
        _positive_int(model["input_size"], "model.input_size")
    model_type = model.get("type", "dual_head")
    if model_type not in ("dual_head", "single_6class"):
        raise ConfigError("'model.type' debe ser 'dual_head' o 'single_6class'")
    if "allow_legacy" in model:
        _boolean(model["allow_legacy"], "model.allow_legacy")

    inference = _mapping(cfg, "inference")
    if "frame_skip" in inference:
        _positive_int(inference["frame_skip"], "inference.frame_skip")
    if "smoothing_window" in inference:
        _positive_int(inference["smoothing_window"], "inference.smoothing_window")
    if "confidence_threshold" in inference:
        threshold = _positive_number(inference["confidence_threshold"], "inference.confidence_threshold", allow_zero=True)
        if threshold > 1.0:
            raise ConfigError("'inference.confidence_threshold' debe estar entre 0.0 y 1.0")

    display = _mapping(cfg, "display")
    for key in ("width", "height"):
        if key in display:
            _positive_int(display[key], f"display.{key}")
    if "font_scale" in display:
        _positive_number(display["font_scale"], "display.font_scale")
    if "font_thickness" in display:
        _positive_int(display["font_thickness"], "display.font_thickness")
    for key in ("color_time", "color_weather"):
        if key in display:
            color = display[key]
            if not isinstance(color, list) or len(color) != 3:
                raise ConfigError(f"'display.{key}' debe ser una lista de 3 enteros BGR")
            for channel in color:
                if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 255:
                    raise ConfigError(f"'display.{key}' debe contener enteros entre 0 y 255")

    record = _mapping(cfg, "record")
    if "enabled" in record:
        _boolean(record["enabled"], "record.enabled")
    if "output_path" in record:
        _string(record["output_path"], "record.output_path")
    if "codec" in record:
        _string(record["codec"], "record.codec")
    if "fps" in record:
        _positive_number(record["fps"], "record.fps")

    labels = _mapping(cfg, "labels")
    _string_list(labels.get("time"), "labels.time")
    _string_list(labels.get("weather"), "labels.weather")

    return cfg


def validate_runtime_config(cfg):
    """Valida lo necesario antes de abrir la cámara (URL resuelta y ruta de modelo)."""
    validate_config(cfg)
    url = str(cfg["camera"].get("url", "")).strip()
    if not url:
        raise ConfigError("'camera.url' no está configurada. Define RTSP_URL/IP_CAMERA_URL o camera.url")
    if "${" in url:
        raise ConfigError(f"'camera.url' contiene variables sin resolver: {url}")
    model_path = str(cfg["model"].get("path", "")).strip()
    if not model_path:
        raise ConfigError("'model.path' no está configurado. Define MODEL_PATH o model.path")
    return cfg


def load_config(config_path=None, require_camera_url=False):
    """Carga config.yaml, aplica defaults y overrides de entorno, y valida.

    - Los valores faltantes se completan desde ``config.yaml`` del proyecto.
    - ``IP_CAMERA_URL`` o ``RTSP_URL`` sobreescriben ``camera.url``.
    - ``RTSP_USER``/``RTSP_PASSWORD`` completan credenciales si la URL no las trae.
    - ``MODEL_PATH`` sobreescribe ``model.path``.
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
        user_cfg = {}
    else:
        user_cfg = _read_yaml(config_path)

    base_cfg = _read_yaml(DEFAULT_CONFIG_PATH)
    cfg = _deep_merge(base_cfg, user_cfg)

    camera = cfg["camera"]
    camera["url"] = os.path.expandvars(str(camera.get("url", "")))

    env_url = _camera_url_from_env()
    if env_url:
        camera["url"] = env_url

    env_model = os.getenv("MODEL_PATH")
    if env_model:
        cfg["model"]["path"] = env_model

    validate_config(cfg)
    if require_camera_url:
        validate_runtime_config(cfg)
    return cfg
