"""CLI de experimentos ML: train, evaluate, baseline, promote, rollback y export."""

import argparse
import json
import os
import sys

from common.model_manifest import load_manifest
from training import train as train_module
from training.baselines import evaluate_baselines
from training.dataset import load_manifest_dataset
from training.evaluate import evaluate_model
from training.export import export_run
from training.registry import (
    GateError,
    RegistryError,
    check_gates,
    merge_gates,
    promote_run,
    rollback,
    write_model_card,
)


def _cmd_train(args):
    train_module.train(args)
    return 0


def _cmd_evaluate(args):
    from tensorflow.keras.models import load_model

    model_path = os.path.join(args.run_dir, "model.keras")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
    model = load_model(model_path, compile=False)
    output_dir = args.output_dir or args.run_dir
    if args.manifest:
        test_gen = load_manifest_dataset(
            args.manifest,
            "test",
            batch_size=args.batch_size,
            img_size=args.img_size,
            roi=args.roi,
            task=args.task,
        )
    else:
        _, _, test_gen = train_module.create_splits(
            args.data_dir,
            batch_size=args.batch_size,
            img_size=args.img_size,
            roi=args.roi,
            task=args.task,
        )
    metrics = evaluate_model(
        model,
        test_gen,
        threshold=args.threshold,
        output_dir=output_dir,
        save_plots=True,
    )
    manifest = load_manifest(model_path) or {}
    config_path = os.path.join(args.run_dir, "config.json")
    config = {}
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
    baseline_metrics = None
    baseline_path = os.path.join(args.run_dir, "baseline_metrics.json")
    if os.path.isfile(baseline_path):
        with open(baseline_path, encoding="utf-8") as f:
            baseline_metrics = json.load(f)
    write_model_card(
        args.run_dir,
        manifest,
        metrics,
        config=config,
        baseline_metrics=baseline_metrics,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def _cmd_baseline(args):
    train_gen = load_manifest_dataset(
        args.manifest,
        "train",
        batch_size=args.batch_size,
        img_size=args.img_size,
        roi=args.roi,
        task=args.task,
    )
    test_gen = load_manifest_dataset(
        args.manifest,
        "test",
        batch_size=args.batch_size,
        img_size=args.img_size,
        roi=args.roi,
        task=args.task,
    )
    results = evaluate_baselines(
        train_gen,
        test_gen,
        seed=args.seed,
        threshold=args.threshold,
    )
    if args.run_dir:
        os.makedirs(args.run_dir, exist_ok=True)
        output_path = os.path.join(args.run_dir, "baseline_metrics.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, sort_keys=True)
            f.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


def _load_baseline_file(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {attr: data.get(attr, {}).get("features", data.get(attr)) for attr in ("time", "weather") if attr in data}


def _cmd_promote(args):
    with open(os.path.join(args.registry_dir, args.run_id, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    gates = None
    if args.gates_json:
        with open(args.gates_json, encoding="utf-8") as f:
            gates = merge_gates(json.load(f))
    baseline_path = args.baseline or os.path.join(args.registry_dir, args.run_id, "baseline_metrics.json")
    baseline_metrics = _load_baseline_file(baseline_path) if os.path.isfile(baseline_path) else None

    run_dir = os.path.join(args.registry_dir, args.run_id)
    manifest = load_manifest(os.path.join(run_dir, "model.keras")) or {}
    config_path = os.path.join(run_dir, "config.json")
    config = {}
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
    try:
        registry = promote_run(
            args.registry_dir,
            args.run_id,
            gates=gates,
            baseline_metrics=baseline_metrics,
        )
    except GateError as exc:
        write_model_card(run_dir, manifest, metrics, config=config, baseline_metrics=baseline_metrics, gate_report=exc.report)
        print(json.dumps(exc.report, indent=2, sort_keys=True))
        return 1
    report = check_gates(metrics, gates=gates, baseline_metrics=baseline_metrics)
    write_model_card(run_dir, manifest, metrics, config=config, baseline_metrics=baseline_metrics, gate_report=report)
    print(json.dumps({"registry": registry, "gates": report}, indent=2, sort_keys=True))
    return 0


def _cmd_rollback(args):
    registry = rollback(args.registry_dir)
    print(json.dumps(registry, indent=2, sort_keys=True))
    return 0


def _cmd_export(args):
    result = export_run(args.run_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Training/evaluation/registry CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a model and create a run directory")
    train_module.add_arguments(train_parser)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a run on a frozen manifest test split")
    eval_parser.add_argument("--run-dir", required=True)
    eval_parser.add_argument("--manifest", default=None)
    eval_parser.add_argument("--data-dir", default="dataset")
    eval_parser.add_argument("--output-dir", default=None)
    eval_parser.add_argument("--batch-size", type=int, default=32)
    eval_parser.add_argument("--img-size", type=int, default=150)
    eval_parser.add_argument("--roi", default=None)
    eval_parser.add_argument("--task", default="both", choices=["both", "time", "weather"])
    eval_parser.add_argument("--threshold", type=float, default=0.0)

    baseline_parser = subparsers.add_parser("baseline", help="Evaluate feature/majority baselines on manifest")
    baseline_parser.add_argument("--manifest", required=True)
    baseline_parser.add_argument("--run-dir", default=None)
    baseline_parser.add_argument("--batch-size", type=int, default=32)
    baseline_parser.add_argument("--img-size", type=int, default=150)
    baseline_parser.add_argument("--roi", default=None)
    baseline_parser.add_argument("--task", default="both", choices=["both", "time", "weather"])
    baseline_parser.add_argument("--seed", type=int, default=42)
    baseline_parser.add_argument("--threshold", type=float, default=0.0)

    promote_parser = subparsers.add_parser("promote", help="Promote a run to champion after gates")
    promote_parser.add_argument("--registry-dir", default="runs")
    promote_parser.add_argument("--run-id", required=True)
    promote_parser.add_argument("--gates-json", default=None)
    promote_parser.add_argument("--baseline", default=None)

    rollback_parser = subparsers.add_parser("rollback", help="Rollback champion to previous run")
    rollback_parser.add_argument("--registry-dir", default="runs")

    export_parser = subparsers.add_parser("export", help="Export run model to SavedModel/TFLite")
    export_parser.add_argument("--run-dir", required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "baseline":
            return _cmd_baseline(args)
        if args.command == "promote":
            return _cmd_promote(args)
        if args.command == "rollback":
            return _cmd_rollback(args)
        if args.command == "export":
            return _cmd_export(args)
    except (GateError, RegistryError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
