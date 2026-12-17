import json
import logging
import os
import subprocess
import tempfile
from types import SimpleNamespace

import capture
import numpy as np
import pytest
from PIL import Image


def _write_png(path, color=(120, 80, 40)):
    Image.fromarray(np.full((48, 64, 3), color, dtype=np.uint8)).save(path)


def _fake_ffmpeg_success(monkeypatch):
    calls = []

    def fake_run(cmd, timeout=None, capture_output=None, text=None, check=None):
        calls.append(cmd)
        _write_png(cmd[-1])
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    return calls


def test_capture_once_success_writes_atomic_file_and_metadata(monkeypatch):
    calls = _fake_ffmpeg_success(monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        result = capture.capture_once(
            "rtsp://user:secret@cam/stream",
            tmp,
            camera_id="cam-01",
            timestamp="20261217_130000",
            retries=1,
        )
        assert result["status"] == "captured"
        assert result["attempts"] == 1
        assert len(result["sha256"]) == 64
        assert result["width"] == 64 and result["height"] == 48
        assert os.path.exists(os.path.join(tmp, "capture_20261217_130000.jpg"))
        assert not os.path.exists(os.path.join(tmp, "capture_20261217_130000.jpg.tmp.jpg"))
        assert len(calls) == 1
        assert "rtsp://user:secret@cam/stream" in calls[0]

        metadata_path = os.path.join(tmp, capture.METADATA_FILENAME)
        with open(metadata_path) as f:
            meta = json.loads(f.readline())
        assert meta["camera_id"] == "cam-01"
        assert meta["status"] == "captured"
        assert "secret" not in json.dumps(meta)


def test_capture_failure_retries_cleans_temp_and_redacts_error(monkeypatch):
    url = "rtsp://admin:top-secret@cam/stream"
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        with open(cmd[-1], "wb") as f:
            f.write(b"not an image")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    with tempfile.TemporaryDirectory() as tmp:
        result = capture.capture_once(
            url,
            tmp,
            timestamp="20261217_130000",
            retries=2,
            retry_delay=0,
            sleep=lambda _s: None,
        )
        assert result["status"] == "failed"
        assert result["attempts"] == 2
        assert len(calls) == 2
        assert not os.path.exists(os.path.join(tmp, "capture_20261217_130000.jpg"))
        assert not os.path.exists(os.path.join(tmp, "capture_20261217_130000.jpg.tmp.jpg"))
        assert "top-secret" not in result["error"]
        assert os.path.exists(os.path.join(tmp, capture.METADATA_FILENAME))


def test_capture_timeout_is_handled(monkeypatch):
    def fake_run(cmd, **_kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    with tempfile.TemporaryDirectory() as tmp:
        result = capture.capture_once(
            "rtsp://cam/stream",
            tmp,
            timeout=1.0,
            retries=1,
            timestamp="20261217_130000",
        )
        assert result["status"] == "failed"
        assert "timeout" in result["error"]


def test_capture_ffmpeg_error_redacts_url(monkeypatch):
    url = "rtsp://admin:secret@cam/stream"

    def fake_run(cmd, **_kwargs):
        return SimpleNamespace(returncode=1, stderr=f"failed opening {url}", stdout="")

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    with tempfile.TemporaryDirectory() as tmp:
        result = capture.capture_once(url, tmp, retries=1, timestamp="20261217_130000")
        assert result["status"] == "failed"
        assert "secret" not in result["error"]
        assert "***@cam" in result["error"]


def test_prune_captures_by_max_files_and_retention(tmp_path):
    now = 1_700_000_000.0
    for i in range(4):
        path = tmp_path / f"capture_2026010{i}_000000.jpg"
        _write_png(str(path))
        os.utime(path, (now - (4 - i) * 3600, now - (4 - i) * 3600))
    # archivo no captura no debe borrarse
    other = tmp_path / "notes.txt"
    other.write_text("x")

    removed = capture.prune_captures(str(tmp_path), max_files=2, now=now)
    assert len(removed) == 2
    assert len([p for p in os.listdir(tmp_path) if p.startswith("capture_")]) == 2
    assert other.exists()

    removed = capture.prune_captures(str(tmp_path), retention_days=0.01, now=now)
    assert len(removed) == 2


def test_run_capture_loop_max_captures_and_validation(monkeypatch):
    _fake_ffmpeg_success(monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        results = capture.run_capture_loop(
            "rtsp://cam/stream",
            tmp,
            interval=0.001,
            max_captures=2,
            retries=1,
            sleep=lambda _s: None,
        )
        assert len(results) == 2
        assert all(r["status"] == "captured" for r in results)
    with pytest.raises(ValueError):
        capture.run_capture_loop("rtsp://cam/stream", tmp, interval=0)


def test_cli_main_success_and_invalid_config(monkeypatch, caplog):
    _fake_ffmpeg_success(monkeypatch)
    caplog.set_level(logging.INFO)
    with tempfile.TemporaryDirectory() as tmp:
        assert (
            capture.main(
                [
                    "--url",
                    "rtsp://user:secret@cam/stream",
                    "--output-dir",
                    tmp,
                    "--max-captures",
                    "1",
                    "--retries",
                    "1",
                ]
            )
            == 0
        )
        assert "secret" not in caplog.text
        assert "***@cam" in caplog.text
        assert capture.main(["--url", "rtsp://cam/stream", "--interval", "0", "--max-captures", "1"]) == 1
