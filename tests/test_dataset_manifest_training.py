import numpy as np
import pytest
from PIL import Image

from datasets.legacy import import_legacy_dataset
from datasets.manifest import read_manifest
from datasets.splits import apply_splits_to_manifest
from training.dataset import create_splits_from_manifest, load_manifest_dataset


def _make_manifest(tmp_path):
    raw = tmp_path / "dataset"
    for label, color in (("day", (200, 100, 50)), ("clear", (50, 100, 200))):
        directory = raw / label
        directory.mkdir(parents=True)
        for i in range(6):
            varied = tuple((channel + i * 7) % 256 for channel in color)
            img = np.full((48, 48, 3), varied, dtype=np.uint8)
            Image.fromarray(img).save(directory / f"capture_2026071{i % 3}_10000{i}.jpg")
    manifest = tmp_path / "manifest.csv"
    import_legacy_dataset(str(raw), str(manifest), camera_id="cam-01")
    apply_splits_to_manifest(str(manifest), seed=42, test_size=0.34, val_size=0.33)
    return manifest


def test_load_manifest_dataset_uses_frozen_split_and_partial_labels(tmp_path):
    manifest = _make_manifest(tmp_path)
    records = read_manifest(str(manifest))
    expected_train = sum(1 for r in records if r["split"] == "train" and r["quality_status"] == "ok")
    gen = load_manifest_dataset(str(manifest), "train", batch_size=max(1, expected_train), img_size=32)
    assert len(gen) == 1
    assert gen.n == expected_train
    X, y = gen[0]
    assert X.shape == (expected_train, 32, 32, 3)
    assert set(y.keys()) == {"time", "weather"}
    # Los registros legacy tienen un solo atributo conocido
    assert np.any(y["time"].sum(axis=1) == 0)
    assert np.any(y["weather"].sum(axis=1) == 0)


def test_create_splits_from_manifest_returns_three_generators(tmp_path):
    manifest = _make_manifest(tmp_path)
    train_gen, val_gen, test_gen = create_splits_from_manifest(str(manifest), batch_size=2, img_size=32)
    assert train_gen.n > 0 and val_gen.n > 0 and test_gen.n > 0
    paths = [set(g.image_paths.tolist()) for g in (train_gen, val_gen, test_gen)]
    assert paths[0].isdisjoint(paths[1])
    assert paths[0].isdisjoint(paths[2])
    assert paths[1].isdisjoint(paths[2])


def test_manifest_dataset_errors_on_missing_or_unknown_split(tmp_path):
    manifest = _make_manifest(tmp_path)
    with pytest.raises(ValueError, match="holdout"):
        load_manifest_dataset(str(manifest), "holdout")
    # Manifest sin split asignado (todo vacío) no puede entrenar
    raw = tmp_path / "raw2"
    (raw / "day").mkdir(parents=True)
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(raw / "day" / "a.jpg")
    unsplit = tmp_path / "unsplit.csv"
    import_legacy_dataset(str(raw), str(unsplit))
    with pytest.raises(ValueError, match="train"):
        create_splits_from_manifest(str(unsplit), batch_size=2, img_size=32)
