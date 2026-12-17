import csv
import os
import tempfile

import numpy as np
import pytest
from PIL import Image

from datasets import cli
from datasets.legacy import import_legacy_dataset
from datasets.manifest import (
    MANIFEST_FIELDS,
    ManifestError,
    analyze_image,
    create_capture_record,
    deduplicate_records,
    parse_capture_timestamp,
    read_manifest,
    resolve_record_path,
    validate_manifest_records,
    validate_record,
    write_manifest,
)


def _save_image(path, color=(120, 80, 40), size=(64, 64)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _make_legacy_dataset(root):
    _save_image(os.path.join(root, "day", "capture_20260714_100000.jpg"))
    _save_image(os.path.join(root, "clear", "capture_20260714_110000.jpg"), color=(40, 80, 200))
    # duplicado exacto de day copiado en clear
    os.makedirs(os.path.join(root, "clear"), exist_ok=True)
    with open(os.path.join(root, "day", "capture_20260714_100000.jpg"), "rb") as src:
        data = src.read()
    with open(os.path.join(root, "clear", "duplicate.jpg"), "wb") as dst:
        dst.write(data)
    os.makedirs(os.path.join(root, "day"), exist_ok=True)
    with open(os.path.join(root, "day", "corrupt.jpg"), "wb") as f:
        f.write(b"not an image")


def test_analyze_image_ok_and_corrupt():
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "good.png")
        _save_image(good)
        info = analyze_image(good)
        assert info["quality_status"] == "ok"
        assert len(info["sha256"]) == 64
        assert len(info["perceptual_hash"]) == 16
        assert (info["width"], info["height"]) == (64, 64)
        assert info["error"] == ""

        bad = os.path.join(tmp, "bad.png")
        with open(bad, "wb") as f:
            f.write(b"broken")
        info_bad = analyze_image(bad)
        assert info_bad["quality_status"] == "corrupt"
        assert info_bad["error"]
        assert info_bad["width"] == 0


def test_parse_capture_timestamp_and_group_id():
    assert parse_capture_timestamp("capture_20260714_100000.jpg") == "2026-07-14T10:00:00Z"
    assert parse_capture_timestamp("other.jpg") == ""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "img.jpg")
        _save_image(path)
        record = create_capture_record(
            path,
            os.path.join(tmp, "manifest.csv"),
            camera_id="cam-01",
            captured_at_utc="2026-07-14T10:00:00Z",
        )
        assert record["group_id"] == "cam-01|2026-07-14"


def test_write_read_manifest_roundtrip_and_relative_path():
    with tempfile.TemporaryDirectory() as tmp:
        image_path = os.path.join(tmp, "raw", "day", "img.png")
        _save_image(image_path)
        manifest_path = os.path.join(tmp, "out", "manifest.csv")
        record = create_capture_record(image_path, manifest_path, light_label="day")
        write_manifest(manifest_path, [record])

        loaded = read_manifest(manifest_path)
        assert len(loaded) == 1
        assert set(MANIFEST_FIELDS).issubset(loaded[0].keys())
        assert loaded[0]["light_label"] == "day"
        assert loaded[0]["sky_label"] == ""
        assert loaded[0]["path"] == os.path.relpath(image_path, start=os.path.dirname(manifest_path))
        assert resolve_record_path(manifest_path, loaded[0]) == image_path

        with open(manifest_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1


def test_validate_record_rejects_invalid_values():
    record = {field: "" for field in MANIFEST_FIELDS}
    record.update(
        {
            "image_id": "a" * 16,
            "sha256": "a" * 64,
            "path": "x.jpg",
            "quality_status": "ok",
            "label_source": "manual",
            "label_version": "v1",
            "ir_mode": "unknown",
        }
    )
    assert validate_record(record)["image_id"] == "a" * 16

    bad = dict(record, ir_mode="maybe")
    with pytest.raises(ManifestError, match="ir_mode"):
        validate_record(bad)

    bad = dict(record, split="holdout")
    with pytest.raises(ManifestError, match="split"):
        validate_record(bad)

    bad = dict(record, sha256="xyz")
    with pytest.raises(ManifestError, match="sha256"):
        validate_record(bad)


def test_import_legacy_preserves_partial_labels_and_dedups():
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "dataset")
        manifest = os.path.join(tmp, "data", "manifest.csv")
        _make_legacy_dataset(raw)

        summary = import_legacy_dataset(raw, manifest, camera_id="legacy")
        assert summary["imported"] == 3
        assert summary["duplicates"] == 1
        assert summary["corrupt"] == 1

        records = read_manifest(manifest)
        by_image = {os.path.basename(r["path"]): r for r in records}
        day = by_image["capture_20260714_100000.jpg"]
        clear = by_image["capture_20260714_110000.jpg"]
        corrupt = by_image["corrupt.jpg"]

        assert day["light_label"] == "day"
        assert day["sky_label"] == ""
        assert clear["light_label"] == ""
        assert clear["sky_label"] == "clear"
        assert day["captured_at_utc"] == "2026-07-14T10:00:00Z"
        assert corrupt["quality_status"] == "corrupt"
        assert corrupt["light_label"] == "day"


def test_deduplicate_records_returns_discarded():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "img.png")
        _save_image(path)
        manifest = os.path.join(tmp, "manifest.csv")
        r1 = create_capture_record(path, manifest, light_label="day")
        r2 = dict(r1, light_label="clear")
        unique, duplicates = deduplicate_records([r1, r2])
        assert len(unique) == 1
        assert len(duplicates) == 1
        assert duplicates[0]["light_label"] == "clear"


def test_validate_manifest_records_detects_missing_and_duplicate():
    with tempfile.TemporaryDirectory() as tmp:
        image_path = os.path.join(tmp, "img.png")
        _save_image(image_path)
        manifest = os.path.join(tmp, "manifest.csv")
        record = create_capture_record(image_path, manifest, light_label="day")
        write_manifest(manifest, [record, dict(record, light_label="clear")])

        summary = validate_manifest_records(manifest)
        assert summary["records"] == 2
        assert summary["duplicate_sha256"] == 1
        assert summary["missing_files"] == 0
        assert summary["ok"] == 2

        os.remove(image_path)
        summary = validate_manifest_records(manifest)
        assert summary["missing_files"] == 2


def test_cli_import_and_validate(tmp_path, capsys):
    raw = str(tmp_path / "dataset")
    manifest = str(tmp_path / "manifest.csv")
    _make_legacy_dataset(raw)

    assert cli.main(["import-legacy", "--raw-dir", raw, "--output", manifest]) == 0
    out = capsys.readouterr().out
    assert '"imported"' in out

    assert cli.main(["validate", "--manifest", manifest]) == 0
    out = capsys.readouterr().out
    assert '"records"' in out

    assert cli.main(["validate", "--manifest", str(tmp_path / "missing.csv")]) == 1
