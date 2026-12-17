import os

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import PyDataset

from common.data import (
    IMG_SIZE,
    TIME_DIR_MAP,
    TIME_LABELS,
    WEATHER_DIR_MAP,
    WEATHER_LABELS,
    iter_images,
    onehot,
    preprocess_image,
)
from datasets.manifest import ManifestError, read_manifest, resolve_record_path
from training.augmentation import ImageAugmenter

RAW_DIR = "dataset"


def load_dataset(raw_dir=RAW_DIR, limit=None):
    """Recorre el dataset raw (directorios por clase) y genera tensores de
    labels OneHot + máscaras de "known" para el dual-head.

    ``limit`` (opcional) acota el número de imágenes leídas por clase para
    inspecciones o pruebas con datasets grandes.
    """
    images = []
    time_labels = []
    weather_labels = []
    time_known = []
    weather_known = []

    for time_label, time_dir in TIME_DIR_MAP.items():
        path = os.path.join(raw_dir, time_dir)
        if not os.path.isdir(path):
            continue
        time_idx = TIME_LABELS.index(time_label)
        for image_path in iter_images(path, limit=limit):
            images.append(image_path)
            time_labels.append(onehot(time_idx, len(TIME_LABELS)))
            weather_labels.append(np.zeros(len(WEATHER_LABELS), dtype=np.float32))
            time_known.append(1.0)
            weather_known.append(0.0)

    for weather_label, weather_dir in WEATHER_DIR_MAP.items():
        path = os.path.join(raw_dir, weather_dir)
        if not os.path.isdir(path):
            continue
        weather_idx = WEATHER_LABELS.index(weather_label)
        for image_path in iter_images(path, limit=limit):
            images.append(image_path)
            time_labels.append(np.zeros(len(TIME_LABELS), dtype=np.float32))
            weather_labels.append(onehot(weather_idx, len(WEATHER_LABELS)))
            time_known.append(0.0)
            weather_known.append(1.0)

    return (
        np.array(images),
        np.array(time_labels),
        np.array(weather_labels),
        np.array(time_known),
        np.array(weather_known),
    )


class DualDataGenerator(PyDataset):
    def __init__(
        self,
        image_paths,
        time_labels,
        weather_labels,
        time_known,
        weather_known,
        batch_size=32,
        augment=False,
        img_size=IMG_SIZE,
        roi=None,
        augment_seed=42,
        task="both",
    ):
        super().__init__()
        if task not in ("both", "time", "weather"):
            raise ValueError(f"task inválida: {task!r}")
        self.task = task
        self.image_paths = image_paths
        self.time_labels = time_labels
        self.weather_labels = weather_labels
        self.time_known = time_known
        self.weather_known = weather_known
        self.batch_size = batch_size
        self.augment = augment
        self.img_size = img_size
        self.roi = roi
        self.n = len(image_paths)
        self.indices = np.arange(self.n)
        self.augmenter = ImageAugmenter(seed=augment_seed) if augment else None

    def __len__(self):
        return int(np.ceil(self.n / self.batch_size))

    def __getitem__(self, idx):
        start = idx * self.batch_size
        end = min(start + self.batch_size, self.n)
        batch_indices = self.indices[start:end]
        batch_size = len(batch_indices)

        X = np.zeros((batch_size, self.img_size, self.img_size, 3), dtype=np.float32)
        y_time = np.zeros((batch_size, len(TIME_LABELS)), dtype=np.float32)
        y_weather = np.zeros((batch_size, len(WEATHER_LABELS)), dtype=np.float32)

        for i, idx in enumerate(batch_indices):
            X[i] = preprocess_image(self.image_paths[idx], img_size=self.img_size, roi=self.roi)
            y_time[i] = self.time_labels[idx]
            y_weather[i] = self.weather_labels[idx]

        if self.task == "time":
            y_weather[:] = 0.0
        elif self.task == "weather":
            y_time[:] = 0.0

        if self.augmenter is not None:
            X = np.stack([self.augmenter.augment(X[i]) for i in range(batch_size)], axis=0).astype(np.float32)

        return X, {"time": y_time, "weather": y_weather}

    def on_epoch_end(self):  # vulture: ignore
        np.random.shuffle(self.indices)


def _make_generator(
    idx_list,
    images,
    time_labels,
    weather_labels,
    time_known,
    weather_known,
    augment,
    batch_size,
    img_size=IMG_SIZE,
    roi=None,
    task="both",
):
    """Construye un DualDataGenerator sobre un subconjunto de índices."""
    return DualDataGenerator(
        image_paths=images[idx_list],
        time_labels=time_labels[idx_list],
        weather_labels=weather_labels[idx_list],
        time_known=time_known[idx_list],
        weather_known=weather_known[idx_list],
        augment=augment,
        batch_size=batch_size,
        img_size=img_size,
        roi=roi,
        task=task,
    )


def create_splits(
    raw_dir=RAW_DIR,
    test_size=0.15,
    val_size=0.15,
    random_state=42,
    batch_size=32,
    limit=None,
    img_size=IMG_SIZE,
    roi=None,
    task="both",
):
    images, time_labels, weather_labels, time_known, weather_known = load_dataset(raw_dir, limit=limit)

    idx = np.arange(len(images))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=random_state)
    train_idx, val_idx = train_test_split(train_idx, test_size=val_size / (1 - test_size), random_state=random_state)

    return (
        _make_generator(
            train_idx, images, time_labels, weather_labels, time_known, weather_known,
            augment=True, batch_size=batch_size, img_size=img_size, roi=roi, task=task,
        ),
        _make_generator(
            val_idx, images, time_labels, weather_labels, time_known, weather_known,
            augment=False, batch_size=batch_size, img_size=img_size, roi=roi, task=task,
        ),
        _make_generator(
            test_idx, images, time_labels, weather_labels, time_known, weather_known,
            augment=False, batch_size=batch_size, img_size=img_size, roi=roi, task=task,
        ),
    )


def get_train_val_generators(
    raw_dir=RAW_DIR, batch_size=32, limit=None, img_size=IMG_SIZE, roi=None, task="both"
):
    train_gen, val_gen, _ = create_splits(
        raw_dir,
        batch_size=batch_size,
        limit=limit,
        img_size=img_size,
        roi=roi,
        task=task,
    )
    return train_gen, val_gen


def load_manifest_dataset(
    manifest_path, split, batch_size=32, augment=False, img_size=IMG_SIZE, roi=None, task="both"
):
    """Construye un ``DualDataGenerator`` desde un split congelado del manifest.

    No vuelve a muestrear ni reordena filas: respeta la asignación persistida en
    la columna ``split`` y descarta registros que no estén ``quality_status='ok'``.
    """
    records = [r for r in read_manifest(manifest_path) if r["split"] == split and r["quality_status"] == "ok"]
    if not records:
        raise ValueError(f"El manifest no tiene registros 'ok' para el split {split!r}")
    records.sort(key=lambda r: (r["image_id"], r["sha256"], r["path"]))

    images = []
    time_labels = []
    weather_labels = []
    time_known = []
    weather_known = []
    for record in records:
        if record["light_label"]:
            if record["light_label"] not in TIME_LABELS:
                raise ManifestError(
                    f"light_label {record['light_label']!r} no está en TIME_LABELS {TIME_LABELS!r}"
                )
            time_labels.append(onehot(TIME_LABELS.index(record["light_label"]), len(TIME_LABELS)))
            time_known.append(1.0)
        else:
            time_labels.append(np.zeros(len(TIME_LABELS), dtype=np.float32))
            time_known.append(0.0)

        if record["sky_label"]:
            if record["sky_label"] not in WEATHER_LABELS:
                raise ManifestError(
                    f"sky_label {record['sky_label']!r} no está en WEATHER_LABELS {WEATHER_LABELS!r}"
                )
            weather_labels.append(onehot(WEATHER_LABELS.index(record["sky_label"]), len(WEATHER_LABELS)))
            weather_known.append(1.0)
        else:
            weather_labels.append(np.zeros(len(WEATHER_LABELS), dtype=np.float32))
            weather_known.append(0.0)

        images.append(resolve_record_path(manifest_path, record))

    return DualDataGenerator(
        image_paths=np.array(images),
        time_labels=np.array(time_labels, dtype=np.float32),
        weather_labels=np.array(weather_labels, dtype=np.float32),
        time_known=np.array(time_known, dtype=np.float32),
        weather_known=np.array(weather_known, dtype=np.float32),
        batch_size=batch_size,
        augment=augment,
        img_size=img_size,
        roi=roi,
        task=task,
    )


def create_splits_from_manifest(
    manifest_path, batch_size=32, img_size=IMG_SIZE, roi=None, task="both"
):
    """Devuelve ``(train_gen, val_gen, test_gen)`` usando splits del manifest."""
    train_gen = load_manifest_dataset(
        manifest_path, "train", batch_size=batch_size, augment=True, img_size=img_size, roi=roi, task=task
    )
    val_gen = load_manifest_dataset(
        manifest_path, "val", batch_size=batch_size, augment=False, img_size=img_size, roi=roi, task=task
    )
    test_gen = load_manifest_dataset(
        manifest_path, "test", batch_size=batch_size, augment=False, img_size=img_size, roi=roi, task=task
    )
    return train_gen, val_gen, test_gen