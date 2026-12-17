import json
import os

import numpy as np
import pytest
import yaml
from PIL import Image

from training import cli
from training.evaluate import compute_classification_metrics
from training.registry import (
    GateError,
    RegistryError,
    check_gates,
    load_registry,
    promote_run,
    rollback,
    write_model_card,
)


def _perfect_metrics():
    time_labels = ["day", "evening", "night"]
    weather_labels = ["clear", "cloudy", "partly_cloudy"]
    time_metrics = compute_classification_metrics(
        [0, 1, 2],
        [0, 1, 2],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        time_labels,
    )
    weather_metrics = compute_classification_metrics(
        [0, 1, 2],
        [0, 1, 2],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        weather_labels,
    )
    return {"time": time_metrics, "weather": weather_metrics, "joint": {"support": 3, "accuracy": 1.0}}


def _fake_run(root, run_id, metrics=None):
    run_dir = os.path.join(root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "model.keras"), "wb") as f:
        f.write(b"fake")
    with open(os.path.join(run_dir, "model.manifest.json"), "w") as f:
        json.dump({"model_version": run_id, "outputs": []}, f)
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics or _perfect_metrics(), f)
    return run_dir


def test_check_gates_pass_and_fail_cases():
    metrics = _perfect_metrics()
    report = check_gates(metrics)
    assert report["passed"] is True
    assert report["violations"] == []

    broken = _perfect_metrics()
    broken["time"]["macro_f1"] = 0.5
    broken["weather"]["per_class"]["cloudy"]["support"] = 0
    broken["weather"]["per_class"]["cloudy"]["recall"] = 0.0
    broken["weather"]["threshold_metrics"]["coverage"] = 0.2
    report = check_gates(broken)
    assert report["passed"] is False
    assert any("time macro_f1" in v for v in report["violations"])
    assert any("weather:cloudy support" in v for v in report["violations"])
    assert any("coverage" in v for v in report["violations"])


def test_check_gates_baseline_comparison():
    metrics = _perfect_metrics()
    baseline = {"time": {"macro_f1": 0.85}, "weather": {"macro_f1": 0.75}}
    assert check_gates(metrics, baseline_metrics=baseline)["passed"] is True
    baseline_high = {"time": {"macro_f1": 1.0}, "weather": {"macro_f1": 0.99}}
    report = check_gates(metrics, baseline_metrics=baseline_high)
    assert report["passed"] is False
    assert any("no supera baseline" in v for v in report["violations"])


def test_promote_and_rollback_lifecycle(tmp_path):
    registry_dir = str(tmp_path)
    _fake_run(registry_dir, "r1")
    _fake_run(registry_dir, "r2")

    registry = promote_run(registry_dir, "r1")
    assert registry["champion"] == "r1"
    assert registry["previous"] is None

    registry = promote_run(registry_dir, "r2")
    assert registry["champion"] == "r2"
    assert registry["previous"] == "r1"

    registry = rollback(registry_dir)
    assert registry["champion"] == "r1"
    assert registry["previous"] == "r2"
    saved = load_registry(registry_dir)
    assert saved["champion"] == "r1"
    assert saved["history"][-1]["action"] == "rollback"

    with pytest.raises(RegistryError, match="inexistente"):
        promote_run(registry_dir, "missing")


def test_gate_failure_does_not_promote(tmp_path):
    registry_dir = str(tmp_path)
    _fake_run(registry_dir, "good")
    bad_metrics = _perfect_metrics()
    bad_metrics["time"]["macro_f1"] = 0.1
    _fake_run(registry_dir, "bad", metrics=bad_metrics)
    promote_run(registry_dir, "good")
    with pytest.raises(GateError) as exc:
        promote_run(registry_dir, "bad")
    assert exc.value.report["passed"] is False
    assert load_registry(registry_dir)["champion"] == "good"


def test_write_model_card_includes_contract_metrics_and_limits(tmp_path):
    manifest = {
        "model_version": "r1",
        "backbone": "cnn_gap",
        "model_type": "dual_head",
        "input_shape": [150, 150, 3],
        "input_color": "RGB",
        "input_range": [0.0, 1.0],
        "normalization": "none",
        "roi": "bottom_half",
        "seed": 42,
        "created_at": "2026-12-17T00:00:00Z",
        "outputs": [
            {"name": "time", "labels": ["day", "evening", "night"]},
            {"name": "weather", "labels": ["clear", "cloudy", "partly_cloudy"]},
        ],
    }
    metrics = _perfect_metrics()
    path = write_model_card(
        str(tmp_path),
        manifest,
        metrics,
        config={"backbone": "cnn_gap"},
        baseline_metrics={"time": {"macro_f1": 0.5}, "weather": {"macro_f1": 0.5}},
        gate_report=check_gates(metrics),
    )
    with open(path, encoding="utf-8") as f:
        text = f.read()
    assert "cnn_gap" in text
    assert "bottom_half" in text
    assert "Macro-F1" in text
    assert "Limitaciones" in text
    assert "PASS" in text


def test_cli_promote_and_rollback(tmp_path, capsys):
    registry_dir = str(tmp_path)
    _fake_run(registry_dir, "r1")
    _fake_run(registry_dir, "r2")
    assert cli.main(["promote", "--registry-dir", registry_dir, "--run-id", "r1"]) == 0
    capsys.readouterr()
    assert cli.main(["promote", "--registry-dir", registry_dir, "--run-id", "r2"]) == 0
    capsys.readouterr()
    assert cli.main(["rollback", "--registry-dir", registry_dir]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["champion"] == "r1"


def test_export_run_creates_saved_model_and_manifest(tmp_path):
    from training.export import export_run
    from training.model import get_model

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model = get_model("cnn_gap", (32, 32, 3))
    model.save(str(run_dir / "model.keras"))
    result = export_run(str(run_dir))
    assert os.path.isdir(result["saved_model"])
    assert os.path.isfile(os.path.join(result["saved_model"], "saved_model.pb"))
    assert os.path.isfile(run_dir / "export" / "export_manifest.json")


def test_train_cli_end_to_end_creates_run_artifacts(tmp_path):
    raw = tmp_path / "dataset"
    for label, color in (("day", (200, 100, 50)), ("clear", (50, 100, 200))):
        directory = raw / label
        directory.mkdir(parents=True)
        for i in range(5):
            varied = tuple((c + i * 9) % 256 for c in color)
            Image.fromarray(np.full((32, 32, 3), varied, dtype=np.uint8)).save(directory / f"img_{i}.png")
    cfg_path = tmp_path / "config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump({"model": {"input_size": 32}, "crop": {"enabled": False}}, f)
    model_dir = tmp_path / "runs"
    code = cli.main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--data-dir",
            str(raw),
            "--model-dir",
            str(model_dir),
            "--backbone",
            "cnn_gap",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--evaluate",
        ]
    )
    assert code == 0
    run_dirs = [p for p in model_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    for name in (
        "model.keras",
        "model.manifest.json",
        "metrics.json",
        "model_card.md",
        "config.json",
        "history.csv",
        "training_plot.png",
    ):
        assert (run_dir / name).exists(), name
