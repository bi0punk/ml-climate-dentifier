import argparse
import json
import os
import random
from datetime import datetime

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from common.config import load_config
from common.data import TIME_LABELS, WEATHER_LABELS
from common.model_manifest import build_manifest, save_manifest
from common.preprocessing import resolve_roi
from training.dataset import (
    create_splits,
    create_splits_from_manifest,
    get_train_val_generators,
)
from training.evaluate import evaluate_model, plot_training_history
from training.model import compile_model, get_model


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def compute_class_weights(one_hot_labels):
    """Pesos balanceados por clase ignorando filas sin etiqueta (todo-cero)."""
    if one_hot_labels is None:
        return None
    arr = np.asarray(one_hot_labels)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return [1.0] * (arr.shape[1] if arr.ndim == 2 else 0)
    known = np.sum(arr, axis=1) > 0
    n_classes = arr.shape[1]
    if not np.any(known):
        return [1.0] * n_classes
    counts = np.bincount(np.argmax(arr[known], axis=1), minlength=n_classes).astype(np.float64)
    present = int(np.sum(counts > 0))
    total = float(np.sum(counts))
    weights = np.zeros(n_classes, dtype=np.float64)
    for idx, count in enumerate(counts):
        weights[idx] = total / (present * count) if count > 0 else 0.0
    return weights.tolist()


def _class_weights_for_generators(args, train_gen):
    if not args.class_weights:
        return None
    weights = {}
    if args.task in ("both", "time"):
        weights["time"] = compute_class_weights(getattr(train_gen, "time_labels", None))
    if args.task in ("both", "weather"):
        weights["weather"] = compute_class_weights(getattr(train_gen, "weather_labels", None))
    return weights


def _write_manifest(model_path, args, img_size, roi, seed, timestamp):
    normalization = "mobilenetv2_minus1_1" if args.backbone == "mobilenetv2" else "none"
    manifest = build_manifest(
        model_version=timestamp,
        model_type="dual_head",
        backbone=args.backbone,
        input_size=img_size,
        time_labels=TIME_LABELS,
        weather_labels=WEATHER_LABELS,
        normalization=normalization,
        roi=roi,
        seed=seed,
    )
    return save_manifest(model_path, manifest)


def train(args):
    print("=" * 60)
    print("ML Climate Dentifier - Training Pipeline v2")
    print("=" * 60)

    cfg = load_config(args.config)
    img_size = cfg["model"]["input_size"]
    roi = resolve_roi(cfg.get("crop"))
    seed = args.seed
    set_seeds(seed)

    test_gen = None
    if args.manifest:
        print(f"Using frozen manifest splits: {args.manifest}")
        train_gen, val_gen, test_gen = create_splits_from_manifest(
            args.manifest,
            batch_size=args.batch_size,
            img_size=img_size,
            roi=roi,
            task=args.task,
        )
    else:
        train_gen, val_gen = get_train_val_generators(
            args.data_dir,
            batch_size=args.batch_size,
            img_size=img_size,
            roi=roi,
            task=args.task,
        )

    print(f"Train batches: {len(train_gen)}, Val batches: {len(val_gen)}")
    print(f"Model backbone: {args.backbone}, task: {args.task}, fine_tune_layers: {args.fine_tune_layers}")
    print(f"Input size: {img_size}, ROI: {roi}, Seed: {seed}")
    print(f"Batch size: {args.batch_size}, Epochs: {args.epochs}, LR: {args.learning_rate}")

    class_weights = _class_weights_for_generators(args, train_gen)
    if class_weights is not None:
        print(f"Class weights: {class_weights}")

    model = get_model(
        backbone=args.backbone,
        input_shape=(img_size, img_size, 3),
        fine_tune_layers=args.fine_tune_layers,
    )
    model = compile_model(model, learning_rate=args.learning_rate, class_weights=class_weights)
    model.summary()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)

    best_path = os.path.join(model_dir, f"best_model_{timestamp}.keras")
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=best_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=args.patience // 2,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(
            filename=os.path.join(model_dir, f"training_log_{timestamp}.csv"),
        ),
    ]

    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    final_path = os.path.join(model_dir, f"weather_classifier_{timestamp}.keras")
    model.save(final_path)
    print(f"\nModel saved: {final_path}")

    if os.path.exists(best_path):
        _write_manifest(best_path, args, img_size, roi, seed, timestamp)
    _write_manifest(final_path, args, img_size, roi, seed, timestamp)

    plot_training_history(history, save_path=os.path.join(model_dir, f"training_plot_{timestamp}.png"))

    if args.evaluate:
        if test_gen is None:
            _, _, test_gen = create_splits(
                args.data_dir,
                batch_size=args.batch_size,
                img_size=img_size,
                roi=roi,
                task=args.task,
            )
        evaluate_model(model, test_gen, threshold=float(cfg["inference"]["confidence_threshold"]))

    config = vars(args)
    config["final_model_path"] = final_path
    with open(os.path.join(model_dir, f"config_{timestamp}.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)

    print("\nDone!")


def main():
    parser = argparse.ArgumentParser(description="Train weather/time classifier v2")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--data-dir", default="dataset", help="Path to raw dataset")
    parser.add_argument("--manifest", default=None, help="Path to dataset manifest with frozen splits")
    parser.add_argument("--model-dir", default="models", help="Where to save models")
    parser.add_argument(
        "--backbone",
        default="cnn",
        choices=["cnn", "cnn_gap", "mobilenetv2"],
        help="Model architecture",
    )
    parser.add_argument("--task", default="both", choices=["both", "time", "weather"], help="Head(s) to train")
    parser.add_argument("--class-weights", action="store_true", help="Use balanced class weights in masked loss")
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=0,
        help="Unfreeze last N MobileNetV2 layers (positive disables frozen base)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=30, help="Max epochs")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation on test set after training")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
