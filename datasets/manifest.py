"""Manifest versionado de capturas (registro único por imagen).

Sustituye el supuesto de "un directorio por etiqueta" por un registro explícito
con campos nullable: una imagen puede tener solo `light_label`, solo `sky_label`
o ambos. Las etiquetas ausentes se representan como cadena vacía y nunca se
inventan.
"""

import csv
import hashlib
import os
import re
from datetime import UTC, datetime
from typing import Any

import cv2
import numpy as np
from PIL import Image

MANIFEST_FIELDS = [
    "image_id",
    "sha256",
    "perceptual_hash",
    "path",
    "captured_at_utc",
    "camera_id",
    "site_id",
    "session_id",
    "roi_version",
    "ir_mode",
    "light_label",
    "sky_label",
    "sky_visible",
    "quality_status",
    "quality_note",
    "label_source",
    "reviewer",
    "label_version",
    "group_id",
    "split",
    "sensor_ref",
    "width",
    "height",
    "blur_score",
    "exposure_mean",
]

REQUIRED_FIELDS = [
    "image_id",
    "sha256",
    "path",
    "quality_status",
    "label_source",
    "label_version",
    "ir_mode",
]

ALLOWED_VALUES = {
    "ir_mode": {"on", "off", "unknown"},
    "quality_status": {"ok", "corrupt"},
    "sky_visible": {"", "yes", "no", "unknown"},
    "split": {"", "train", "val", "test"},
}

_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_CAPTURE_TS = re.compile(r"capture_(\d{8}_\d{6})")


class ManifestError(ValueError):
    """Error de contrato del manifest de dataset."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(gray_image):
    """dHash 64-bit (hex) a partir de una imagen en escala de grises."""
    small = np.asarray(
        Image.fromarray(gray_image).resize((9, 8), Image.Resampling.LANCZOS),
        dtype=np.int16,
    )
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def analyze_image(image_path):
    """Calcula hashes y métricas básicas de calidad de una imagen.

    Devuelve un dict con ``sha256``, ``perceptual_hash``, ``width``, ``height``,
    ``blur_score``, ``exposure_mean``, ``quality_status`` y ``error``. Un archivo
    que no se puede decodificar queda como ``quality_status='corrupt'`` sin
    lanzar excepción.
    """
    result = {
        "sha256": "",
        "perceptual_hash": "",
        "width": 0,
        "height": 0,
        "blur_score": 0.0,
        "exposure_mean": 0.0,
        "quality_status": "corrupt",
        "error": "",
    }
    try:
        result["sha256"] = file_sha256(image_path)
    except OSError as exc:
        result["error"] = f"read_error: {exc}"
        return result

    try:
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
            gray = np.asarray(img.convert("L"), dtype=np.uint8)
        blur = float(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F).var())
        result.update(
            {
                "perceptual_hash": compute_dhash(gray),
                "width": int(width),
                "height": int(height),
                "blur_score": round(blur, 4),
                "exposure_mean": round(float(gray.mean()), 4),
                "quality_status": "ok",
            }
        )
    except Exception as exc:  # imagen corrupta o formato no soportado
        result["error"] = f"decode_error: {exc}"
    return result


def parse_capture_timestamp(filename):
    """Extrae ``captured_at_utc`` de nombres ``capture_YYYYMMDD_HHMMSS``.

    Los nombres históricos no incluyen zona horaria; se asume UTC de forma
    explícita. Si el nombre no matchea devuelve cadena vacía.
    """
    match = _CAPTURE_TS.search(os.path.basename(filename))
    if not match:
        return ""
    try:
        dt = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return ""
    return dt.isoformat().replace("+00:00", "Z")


def infer_group_id(image_path, captured_at_utc, camera_id):
    """Agrupa capturas por cámara+día si hay timestamp; si no, por archivo.

    Evita que frames de la misma sesión/día caigan en splits distintos.
    """
    camera = camera_id or "legacy"
    if captured_at_utc:
        day = captured_at_utc[:10]
        return f"{camera}|{day}"
    parent = os.path.basename(os.path.dirname(os.path.abspath(image_path))) or "root"
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return f"{camera}|{parent}|{stem}"


def empty_record():
    return {field: "" for field in MANIFEST_FIELDS}


def create_capture_record(
    image_path,
    manifest_path,
    *,
    camera_id="legacy",
    site_id="",
    session_id="",
    roi_version="",
    ir_mode="unknown",
    light_label="",
    sky_label="",
    sky_visible="unknown",
    label_source="legacy_directory",
    reviewer="",
    label_version="legacy-v1",
    group_id=None,
    sensor_ref="",
    captured_at_utc=None,
):
    """Construye y valida un registro de captura para el manifest."""
    analysis = analyze_image(image_path)
    captured = captured_at_utc if captured_at_utc is not None else parse_capture_timestamp(image_path)
    record = empty_record()
    record.update(
        {
            "image_id": analysis["sha256"][:16] if analysis["sha256"] else "",
            "sha256": analysis["sha256"],
            "perceptual_hash": analysis["perceptual_hash"],
            "path": relative_path_for_manifest(manifest_path, image_path),
            "captured_at_utc": captured,
            "camera_id": camera_id,
            "site_id": site_id,
            "session_id": session_id,
            "roi_version": roi_version,
            "ir_mode": ir_mode,
            "light_label": light_label,
            "sky_label": sky_label,
            "sky_visible": sky_visible,
            "quality_status": analysis["quality_status"],
            "quality_note": analysis["error"],
            "label_source": label_source,
            "reviewer": reviewer,
            "label_version": label_version,
            "group_id": group_id if group_id is not None else infer_group_id(image_path, captured, camera_id),
            "split": "",
            "sensor_ref": sensor_ref,
            "width": str(analysis["width"]),
            "height": str(analysis["height"]),
            "blur_score": str(analysis["blur_score"]),
            "exposure_mean": str(analysis["exposure_mean"]),
        }
    )
    return validate_record(record)


def validate_record(record):
    """Valida un registro y devuelve una copia normalizada a strings."""
    if not isinstance(record, dict):
        raise ManifestError("El registro debe ser un diccionario")
    normalized = empty_record()
    for field in REQUIRED_FIELDS:
        if field not in record or record[field] is None or str(record[field]) == "":
            raise ManifestError(f"Falta el campo requerido '{field}' en el registro")
    for field in MANIFEST_FIELDS:
        value = record.get(field, "")
        normalized[field] = "" if value is None else str(value)

    if normalized["sha256"] and not _HEX_64.match(normalized["sha256"]):
        raise ManifestError(f"sha256 inválido: {normalized['sha256']!r}")
    for field, allowed in ALLOWED_VALUES.items():
        if normalized[field] not in allowed:
            raise ManifestError(f"Valor inválido para '{field}': {normalized[field]!r}")
    return normalized


def relative_path_for_manifest(manifest_path, image_path):
    base = os.path.dirname(os.path.abspath(manifest_path))
    return os.path.relpath(os.path.abspath(image_path), start=base)


def resolve_record_path(manifest_path, record):
    path = record["path"]
    if os.path.isabs(path):
        return path
    base = os.path.dirname(os.path.abspath(manifest_path))
    return os.path.normpath(os.path.join(base, path))


def write_manifest(manifest_path, records):
    """Escribe el manifest CSV de forma atómica y ordenada."""
    normalized = [validate_record(r) for r in records]
    parent = os.path.dirname(os.path.abspath(manifest_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = manifest_path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in normalized:
            writer.writerow(record)
    os.replace(tmp_path, manifest_path)
    return manifest_path


def read_manifest(manifest_path):
    """Lee un manifest CSV y valida campos requeridos de cada registro."""
    with open(manifest_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ManifestError(f"Manifest vacío o sin cabecera: {manifest_path}")
        missing = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ManifestError(f"Manifest sin columnas requeridas {missing}: {manifest_path}")
        return [validate_record(row) for row in reader]


def deduplicate_records(records):
    """Elimina duplicados exactos por sha256 conservando el primero.

    Devuelve ``(únicos, duplicados)`` donde ``duplicados`` es la lista de
    registros descartados para reporte.
    """
    unique = []
    duplicates = []
    seen = set()
    for record in records:
        rec = validate_record(record)
        sha = rec["sha256"]
        if not sha:
            unique.append(rec)
            continue
        if sha in seen:
            duplicates.append(rec)
            continue
        seen.add(sha)
        unique.append(rec)
    return unique, duplicates


def validate_manifest_records(manifest_path, check_files=True):
    """Audita un manifest: duplicados, existencia y calidad de archivos."""
    records = read_manifest(manifest_path)
    summary: dict[str, Any] = {
        "records": len(records),
        "unique_sha256": len({r["sha256"] for r in records if r["sha256"]}),
        "duplicate_sha256": 0,
        "missing_files": 0,
        "corrupt": 0,
        "ok": 0,
        "issues": [],
    }
    seen = set()
    for record in records:
        sha = record["sha256"]
        if sha in seen:
            summary["duplicate_sha256"] += 1
            summary["issues"].append(f"duplicado sha256: {record['path']}")
        elif sha:
            seen.add(sha)

        if record["quality_status"] == "corrupt":
            summary["corrupt"] += 1
            summary["issues"].append(f"corrupto en manifest: {record['path']} ({record['quality_note']})")
        elif record["quality_status"] == "ok":
            summary["ok"] += 1

        if check_files:
            resolved = resolve_record_path(manifest_path, record)
            if not os.path.exists(resolved):
                summary["missing_files"] += 1
                summary["issues"].append(f"archivo faltante: {record['path']}")
                continue
            if record["sha256"]:
                actual_sha = file_sha256(resolved)
                if actual_sha != record["sha256"]:
                    summary["issues"].append(f"sha256 no coincide con archivo: {record['path']}")
    return summary
