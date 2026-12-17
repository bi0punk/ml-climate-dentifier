import json
import os
import tempfile

import pytest

from datasets import cli
from datasets.manifest import empty_record, read_manifest, write_manifest
from datasets.splits import (
    SplitError,
    apply_splits_to_manifest,
    assign_splits,
    enforce_min_support,
    validate_no_leakage,
)


def _record(index, group=None, light="", sky="", sha=None, quality="ok"):
    record = empty_record()
    sha = sha or f"{index:064x}"
    record.update(
        {
            "image_id": sha[:16],
            "sha256": sha,
            "path": f"img_{index}.png",
            "group_id": group if group is not None else f"g{index}",
            "light_label": light,
            "sky_label": sky,
            "quality_status": quality,
            "label_source": "manual",
            "label_version": "v1",
            "ir_mode": "unknown",
        }
    )
    return record


def _many_records(n=40):
    labels = ["day", "evening", "night"]
    skies = ["clear", "cloudy", "partly_cloudy"]
    records = []
    for i in range(n):
        # 2-3 imágenes por grupo para forzar componentes
        group = f"cam|2026-07-{i // 3:02d}"
        records.append(
            _record(
                i,
                group=group,
                light=labels[i % len(labels)],
                sky=skies[(i // 2) % len(skies)],
            )
        )
    return records


def test_assign_splits_deterministic_and_all_ok_assigned():
    records = _many_records()
    updated1, summary1 = assign_splits(records, seed=42, test_size=0.2, val_size=0.2)
    updated2, summary2 = assign_splits(records, seed=42, test_size=0.2, val_size=0.2)
    assert summary1 == summary2
    assert summary1["sizes"]["train"] + summary1["sizes"]["val"] + summary1["sizes"]["test"] == len(records)
    assert [r["split"] for r in updated1] == [r["split"] for r in updated2]
    assert summary1["split_id"] == summary2["split_id"]
    assert summary1["components"] == len({r["group_id"] for r in records})
    validate_no_leakage(updated1)


def test_assign_splits_keeps_groups_and_duplicate_hashes_together():
    shared_sha = "a" * 64
    records = [
        _record(1, group="g1", light="day"),
        _record(2, group="g1", light="night"),
        _record(3, group="g2", light="day", sha=shared_sha),
        _record(4, group="g3", light="night", sha=shared_sha),
        _record(5, group="g4", light="evening"),
        _record(6, group="g5", light="day"),
    ]
    updated, summary = assign_splits(records, seed=7, test_size=0.34, val_size=0.33)
    splits_by_group: dict[str, set[str]] = {}
    for r in updated:
        splits_by_group.setdefault(r["group_id"], set()).add(r["split"])
    assert all(len(splits) == 1 for splits in splits_by_group.values())
    # sha compartido entre g2 y g3 queda en el mismo componente/split
    splits_sha = {r["split"] for r in updated if r["sha256"] == shared_sha}
    assert len(splits_sha) == 1
    assert summary["components"] == 4


def test_corrupt_records_are_not_assigned():
    records = _many_records(10) + [_record(99, group="bad", quality="corrupt")]
    updated, summary = assign_splits(records)
    corrupt = next(r for r in updated if r["group_id"] == "bad")
    assert corrupt["split"] == ""
    assert summary["skipped_non_ok"] == 1
    assert summary["records"] == 10


def test_support_table_and_missing_classes():
    records = [
        _record(1, group="g1", light="day", sky="clear"),
        _record(2, group="g2", light="night", sky="cloudy"),
        _record(3, group="g3", light="day", sky="clear"),
        _record(4, group="g4", light="evening", sky="partly_cloudy"),
    ]
    _, summary = assign_splits(records, seed=1, test_size=0.25, val_size=0.25)
    assert summary["support"]["time"]["day"].keys() == {"train", "val", "test"}
    assert any(item["split"] == "test" for item in summary["missing_support"])
    with pytest.raises(SplitError, match="Soporte insuficiente"):
        enforce_min_support(summary["support"], min_test_support=1)


def test_invalid_ratios_and_empty_records_raise():
    with pytest.raises(SplitError):
        assign_splits(_many_records(4), test_size=0.5, val_size=0.5)
    with pytest.raises(SplitError, match="quality_status"):
        assign_splits([_record(1, quality="corrupt")])
    with pytest.raises(SplitError):
        assign_splits([])


def test_validate_no_leakage_detects_violation():
    records = [
        _record(1, group="same"),
        _record(2, group="same"),
    ]
    records[0]["split"] = "train"
    records[1]["split"] = "test"
    with pytest.raises(SplitError, match="Fuga"):
        validate_no_leakage(records)


def test_apply_splits_writes_manifest_and_summary(tmp_path):
    manifest = tmp_path / "manifest.csv"
    records = _many_records(30)
    write_manifest(str(manifest), records)

    output = tmp_path / "split_manifest.csv"
    summary = apply_splits_to_manifest(str(manifest), str(output), seed=3, test_size=0.2, val_size=0.2)
    assert output.exists()
    summary_path = tmp_path / "split_manifest.csv.split.json"
    assert summary["summary_path"] == str(summary_path)
    with open(summary_path) as f:
        saved = json.load(f)
    assert saved["split_id"] == summary["split_id"]
    assert saved["seed"] == 3

    loaded = read_manifest(str(output))
    assert all(r["split"] in {"train", "val", "test"} for r in loaded)
    validate_no_leakage(loaded)


def test_cli_split_command(tmp_path, capsys):
    manifest = str(tmp_path / "manifest.csv")
    write_manifest(manifest, _many_records(30))
    assert cli.main(["split", "--manifest", manifest, "--seed", "5"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["seed"] == 5
    assert data["split_id"]

    # Política imposible -> error controlado
    assert cli.main(["split", "--manifest", manifest, "--min-test-support", "100"]) == 1
    assert "Soporte insuficiente" in capsys.readouterr().err


def test_split_manifest_sidecar_does_not_depend_on_cwd():
    with tempfile.TemporaryDirectory() as tmp:
        manifest = os.path.join(tmp, "m.csv")
        write_manifest(manifest, _many_records(12))
        summary = apply_splits_to_manifest(manifest, seed=1)
        assert os.path.exists(manifest + ".split.json")
        assert summary["manifest"] == manifest
