import os
import sys
import tempfile

import build_dataset
import pytest
from label_captures import infer_time_of_day, process_captures

from constants import TIME_DIR_MAP


def _make_dirs(root, names):
    for name in names:
        path = os.path.join(root, name)
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "sample.jpg"), "wb") as f:
            f.write(b"\xff\xd8\xff\xe0junk")
    return root


# ---- build_dataset ----

def test_analyze_dataset():
    with tempfile.TemporaryDirectory() as tmp:
        _make_dirs(tmp, ["day", "clear"])
        stats = build_dataset.analyze_dataset(tmp)
        assert stats == {"day": 1, "clear": 1}


def test_analyze_dataset_empty_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "day"))
        stats = build_dataset.analyze_dataset(tmp)
        assert stats == {"day": 0}


def test_analyze_dataset_ignores_non_images():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "day")
        os.makedirs(path)
        with open(os.path.join(path, "a.jpg"), "wb") as f:
            f.write(b"x")
        with open(os.path.join(path, "b.txt"), "w") as f:
            f.write("x")
        stats = build_dataset.analyze_dataset(tmp)
        assert stats["day"] == 1


def test_build_combined_dataset_refuses_false_labels():
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "raw")
        out = os.path.join(tmp, "out")
        _make_dirs(raw, ["day", "clear"])
        with pytest.raises(ValueError, match="etiquetas combinadas"):
            build_dataset.build_combined_dataset(raw, out, symlink=False)


def test_main_analyze_prints_stats(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        _make_dirs(tmp, ["day"])
        old = sys.argv
        try:
            sys.argv = ["build_dataset.py", "--raw-dir", tmp, "--analyze"]
            build_dataset.main()
        finally:
            sys.argv = old
        out = capsys.readouterr().out
        assert "Dataset Analysis" in out
        assert "day" in out


def test_main_build_is_disabled(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "raw")
        _make_dirs(raw, ["day", "clear"])
        old = sys.argv
        try:
            sys.argv = ["build_dataset.py", "--raw-dir", raw]
            with pytest.raises(SystemExit) as exc:
                build_dataset.main()
        finally:
            sys.argv = old
        assert exc.value.code == 1
        assert "deshabilitada" in capsys.readouterr().err


# ---- label_captures ----

def test_infer_time_of_day():
    assert infer_time_of_day(5) == "night"
    assert infer_time_of_day(6) == "day"
    assert infer_time_of_day(11) == "day"
    assert infer_time_of_day(12) == "day"
    assert infer_time_of_day(17) == "day"
    assert infer_time_of_day(18) == "evening"
    assert infer_time_of_day(20) == "evening"
    assert infer_time_of_day(21) == "night"
    assert infer_time_of_day(23) == "night"


def test_process_captures_symlink():
    with tempfile.TemporaryDirectory() as tmp:
        cap = os.path.join(tmp, "captures")
        out = os.path.join(tmp, "out")
        os.makedirs(cap)
        files = {
            "capture_20260714_100000.jpg": "day",
            "capture_20260714_191500.jpg": "evening",
            "capture_20260715_020000.png": "night",
            "capture_20260715_030000.jpeg": "night",
        }
        for fname in files:
            with open(os.path.join(cap, fname), "wb") as f:
                f.write(b"\xff\xd8")

        stats = process_captures(cap, out)
        assert stats["day"] == 1
        assert stats["evening"] == 1
        assert stats["night"] == 2
        assert stats["unknown"] == 0
        assert stats["skipped"] == 0

        for label in {"day", "evening", "night"}:
            for fname in files:
                if files[fname] == label:
                    dst = os.path.join(out, TIME_DIR_MAP[label], fname)
                    assert os.path.islink(dst)
                    assert os.path.exists(dst)
                    assert os.path.isabs(os.readlink(dst))


def test_process_captures_copy_and_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        cap = os.path.join(tmp, "captures")
        out = os.path.join(tmp, "out")
        os.makedirs(cap)
        with open(os.path.join(cap, "capture_badname.jpg"), "wb") as f:
            f.write(b"x")
        with open(os.path.join(cap, "notes.txt"), "w") as f:
            f.write("x")
        with open(os.path.join(cap, "capture_20260714_100000.jpg"), "wb") as f:
            f.write(b"x")

        stats = process_captures(cap, out, copy=True)
        assert stats["unknown"] == 1
        assert stats["skipped"] == 1
        assert stats["day"] == 1
        dst = os.path.join(out, "day", "capture_20260714_100000.jpg")
        assert os.path.exists(dst)
        assert not os.path.islink(dst)


def test_process_captures_uppercase_extension_and_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        cap = os.path.join(tmp, "captures")
        out = os.path.join(tmp, "out")
        os.makedirs(cap)
        fname = "capture_20260714_100000.PNG"
        with open(os.path.join(cap, fname), "wb") as f:
            f.write(b"\x89PNG")

        first = process_captures(cap, out)
        second = process_captures(cap, out)
        assert first["day"] == 1
        assert first["unknown"] == 0
        assert second["day"] == 1
        assert second["collisions"] == 0
        dst = os.path.join(out, "day", fname)
        assert os.path.islink(dst)
        assert os.path.exists(dst)