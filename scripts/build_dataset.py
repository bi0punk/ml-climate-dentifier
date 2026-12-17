import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.data import image_count

RAW_DIR = "dataset"


def analyze_dataset(raw_dir):
    stats = {}
    for root, dirs, _ in os.walk(raw_dir):
        for d in dirs:
            path = os.path.join(root, d)
            stats[d] = image_count(path)
    return stats


def build_combined_dataset(raw_dir, output_dir, symlink=True, limit=None):
    """Deshabilitado: no se pueden inventar etiquetas combinadas.

    Cada imagen del dataset actual tiene como máximo un atributo etiquetado
    (tiempo O clima). Duplicarla en las 3 combinaciones del otro atributo crea
    etiquetas falsas mutuamente excluyentes. La exportación combinada solo será
    válida cuando exista un manifest con etiquetas confirmadas para ambos
    atributos (ver roadmap de Data Foundation).
    """
    raise ValueError(
        "build_combined_dataset está deshabilitado: no se pueden generar "
        "etiquetas combinadas a partir de imágenes con un solo atributo conocido. "
        "Usa --analyze para inspeccionar el dataset con etiquetas parciales."
    )


def main():
    parser = argparse.ArgumentParser(description="Analyze raw time/weather dataset directories")
    parser.add_argument("--raw-dir", default=RAW_DIR)
    parser.add_argument("--analyze", action="store_true", help="Only analyze, don't build")
    args = parser.parse_args()

    stats = analyze_dataset(args.raw_dir)
    print("=" * 50)
    print("Dataset Analysis (raw)")
    print("=" * 50)
    for k, v in sorted(stats.items()):
        print(f"  {k:35s}: {v:5d} images")
    total_raw = sum(stats.values())
    print(f"  {'TOTAL':35s}: {total_raw:5d} images")

    if args.analyze:
        return

    print(
        "\nLa exportación a clases combinadas está deshabilitada para evitar "
        "etiquetas falsas. Usa --analyze o migra al manifest de dataset.",
        file=sys.stderr,
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
