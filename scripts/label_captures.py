import argparse
import json
import os
import shutil
from datetime import datetime

from constants import TIME_DIR_MAP

CAPTURES_DIR = "captures"
OUTPUT_DIR = "data/captures_labeled"


def infer_time_of_day(hour):
    if 6 <= hour < 18:
        return "day"
    if 18 <= hour < 21:
        return "evening"
    return "night"


def process_captures(captures_dir, output_dir, copy=False):
    os.makedirs(output_dir, exist_ok=True)
    stats = {"day": 0, "evening": 0, "night": 0, "unknown": 0, "skipped": 0, "collisions": 0}

    for fname in os.listdir(captures_dir):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            stats["skipped"] += 1
            continue

        try:
            stem = os.path.splitext(fname)[0]
            ts_part = stem[len("capture_") :] if stem.startswith("capture_") else stem
            dt = datetime.strptime(ts_part, "%Y%m%d_%H%M%S")
            time_label = infer_time_of_day(dt.hour)
        except (ValueError, IndexError):
            stats["unknown"] += 1
            continue

        time_dir = os.path.join(output_dir, TIME_DIR_MAP[time_label])
        os.makedirs(time_dir, exist_ok=True)

        src = os.path.abspath(os.path.join(captures_dir, fname))
        dst = os.path.join(time_dir, fname)

        if copy:
            if os.path.lexists(dst) and os.path.samefile(src, dst):
                stats["collisions"] += 1
                continue
            shutil.copy2(src, dst)
        else:
            if os.path.lexists(dst):
                if os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src):
                    pass  # ya enlazado correctamente (idempotente)
                else:
                    stats["collisions"] += 1
                    continue
            else:
                os.symlink(src, dst)

        stats[time_label] += 1

    return stats


def main():
    parser = argparse.ArgumentParser(description="Label captures by timestamp")
    parser.add_argument("--captures-dir", default=CAPTURES_DIR)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--copy", action="store_true", help="Copy instead of symlink")
    args = parser.parse_args()

    stats = process_captures(args.captures_dir, args.output_dir, copy=args.copy)

    print("=" * 50)
    print("Captures Labeled by Time of Day")
    print("=" * 50)
    for k, v in stats.items():
        print(f"  {k:15s}: {v:5d}")
    labeled = sum(stats[k] for k in ("day", "evening", "night"))
    print(f"  {'TOTAL':15s}: {labeled:5d}")

    with open(os.path.join(args.output_dir, "label_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
