"""CLI de contrato de datos: import-legacy y validate."""

import argparse
import json
import sys

from datasets.legacy import import_legacy_dataset
from datasets.manifest import ManifestError, validate_manifest_records


def build_parser():
    parser = argparse.ArgumentParser(description="Dataset manifest tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser("import-legacy", help="Import legacy class directories into a manifest")
    import_parser.add_argument("--raw-dir", default="dataset")
    import_parser.add_argument("--output", default="data/legacy_manifest.csv")
    import_parser.add_argument("--camera-id", default="legacy")
    import_parser.add_argument("--site-id", default="")
    import_parser.add_argument("--label-source", default="legacy_directory")
    import_parser.add_argument("--label-version", default="legacy-v1")
    import_parser.add_argument("--limit-per-class", type=int, default=None)

    validate_parser = subparsers.add_parser("validate", help="Validate a dataset manifest")
    validate_parser.add_argument("--manifest", required=True)
    validate_parser.add_argument("--no-files", action="store_true", help="Skip filesystem checks")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "import-legacy":
            summary = import_legacy_dataset(
                args.raw_dir,
                args.output,
                camera_id=args.camera_id,
                site_id=args.site_id,
                label_source=args.label_source,
                label_version=args.label_version,
                limit_per_class=args.limit_per_class,
            )
        else:
            summary = validate_manifest_records(args.manifest, check_files=not args.no_files)
    except (ManifestError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
