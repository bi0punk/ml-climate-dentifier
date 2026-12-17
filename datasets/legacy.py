"""Migración del dataset legacy por directorios a manifest con etiquetas parciales."""

import os

from common.data import is_image_file
from constants import TIME_DIR_MAP, WEATHER_DIR_MAP
from datasets.manifest import (
    create_capture_record,
    deduplicate_records,
    write_manifest,
)


def _legacy_time_dirs():
    dirs = {time_dir: label for label, time_dir in TIME_DIR_MAP.items()}
    # Compatibilidad con el layout antiguo de label_captures.py.
    dirs.setdefault("night", "night")
    return dirs


def _iter_dir_images(path, limit=None):
    count = 0
    for fname in sorted(os.listdir(path)):
        if not is_image_file(fname):
            continue
        full_path = os.path.join(path, fname)
        if not os.path.isfile(full_path):
            continue
        yield full_path
        count += 1
        if limit is not None and count >= limit:
            return


def import_legacy_dataset(
    raw_dir,
    manifest_path,
    *,
    camera_id="legacy",
    site_id="",
    label_source="legacy_directory",
    label_version="legacy-v1",
    limit_per_class=None,
):
    """Importa `dataset/<clase>/` a un manifest sin inventar atributos.

    - directorios de tiempo -> ``light_label`` conocido, ``sky_label`` vacío.
    - directorios de clima -> ``sky_label`` conocido, ``light_label`` vacío.
    - duplicados exactos por sha256 se omiten y se reportan.
    - archivos corruptos se registran con ``quality_status='corrupt'``.
    """
    records = []
    time_dirs = _legacy_time_dirs()
    weather_dirs = {time_dir: label for label, time_dir in WEATHER_DIR_MAP.items()}

    def _collect(dir_map, field):
        for dirname, label in sorted(dir_map.items()):
            directory = os.path.join(raw_dir, dirname)
            if not os.path.isdir(directory):
                continue
            for image_path in _iter_dir_images(directory, limit=limit_per_class):
                kwargs = {field: label}
                records.append(
                    create_capture_record(
                        image_path,
                        manifest_path,
                        camera_id=camera_id,
                        site_id=site_id,
                        label_source=label_source,
                        label_version=label_version,
                        **kwargs,
                    )
                )

    _collect(time_dirs, "light_label")
    _collect(weather_dirs, "sky_label")

    unique, duplicates = deduplicate_records(records)
    unique.sort(key=lambda r: r["path"])
    write_manifest(manifest_path, unique)

    return {
        "found": len(records),
        "imported": len(unique),
        "duplicates": len(duplicates),
        "corrupt": sum(1 for r in unique if r["quality_status"] == "corrupt"),
        "ok": sum(1 for r in unique if r["quality_status"] == "ok"),
        "manifest": manifest_path,
    }
