"""Splits congelados con agrupación por sesión/cámara y deduplicación por hash.

Garantiza que ningún ``group_id`` ni ``sha256`` aparezca en más de un split,
persiste la asignación en el manifest y genera un resumen auditable de soporte
por atributo/clase.
"""

import hashlib
import json
import os
import random
from collections import defaultdict

from datasets.manifest import read_manifest, validate_record, write_manifest

SPLITS = ("train", "val", "test")


class SplitError(ValueError):
    """Error de política o integridad al generar/validar splits."""


def _find(parent, item):
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def _union(parent, a, b):
    root_a = _find(parent, a)
    root_b = _find(parent, b)
    if root_a != root_b:
        parent[root_b] = root_a


def _leakage_components(records):
    """Agrupa índices que comparten ``group_id`` o ``sha256`` (union-find)."""
    n = len(records)
    parent = list(range(n))
    by_group: dict[str, int] = {}
    by_sha: dict[str, int] = {}
    for i, record in enumerate(records):
        group = record.get("group_id") or f"__record_{i}"
        if group in by_group:
            _union(parent, i, by_group[group])
        else:
            by_group[group] = i
        sha = record.get("sha256")
        if sha:
            if sha in by_sha:
                _union(parent, i, by_sha[sha])
            else:
                by_sha[sha] = i

    components = defaultdict(list)
    for i in range(n):
        components[_find(parent, i)].append(i)
    result = list(components.values())
    result.sort(key=lambda idxs: min((records[i].get("path", ""), records[i].get("image_id", "")) for i in idxs))
    return result


def _support_table(records):
    support: dict[str, dict[str, dict[str, int]]] = {"time": {}, "weather": {}}
    for record in records:
        split = record["split"]
        if split not in SPLITS:
            continue
        for attr, field in (("time", "light_label"), ("weather", "sky_label")):
            label = record.get(field, "")
            if not label:
                continue
            support[attr].setdefault(label, {s: 0 for s in SPLITS})
            support[attr][label][split] += 1
    return {
        attr: {cls: {s: counts[s] for s in SPLITS} for cls, counts in sorted(classes.items())}
        for attr, classes in support.items()
    }


def _missing_support(support):
    missing = []
    for attr, classes in support.items():
        for cls, counts in classes.items():
            for split in SPLITS:
                if counts[split] == 0:
                    missing.append({"attribute": attr, "class": cls, "split": split})
    return missing


def validate_no_leakage(records):
    """Verifica que grupos y hashes no se repitan entre splits."""
    group_splits: dict[str, str] = {}
    sha_splits: dict[str, str] = {}
    problems = []
    for record in records:
        split = record.get("split", "")
        if split not in SPLITS:
            continue
        group = record.get("group_id") or f"__record_{record.get('image_id', '')}"
        previous = group_splits.setdefault(group, split)
        if previous != split:
            problems.append(f"group_id {group!r} en {previous!r} y {split!r}")
        sha = record.get("sha256")
        if sha:
            previous = sha_splits.setdefault(sha, split)
            if previous != split:
                problems.append(f"sha256 {sha[:12]}... en {previous!r} y {split!r}")
    if problems:
        raise SplitError("Fuga detectada entre splits: " + "; ".join(problems))


def assign_splits(records, *, seed=42, test_size=0.15, val_size=0.15):
    """Asigna splits determinísticos a registros ``quality_status='ok'``.

    Los registros que comparten ``group_id`` o ``sha256`` forman un componente
    inseparable y se asigna completo a un solo split. Los registros no ``ok``
    (p. ej. corruptos) quedan con ``split=''``.
    """
    if not (0 < test_size < 1) or not (0 < val_size < 1) or test_size + val_size >= 1:
        raise SplitError("test_size y val_size deben estar en (0,1) y sumar menos de 1")

    normalized = [validate_record(r) for r in records]
    ok_indices = [i for i, r in enumerate(normalized) if r["quality_status"] == "ok"]
    if not ok_indices:
        raise SplitError("No hay registros con quality_status='ok' para dividir")

    ok_records = [normalized[i] for i in ok_indices]
    components = _leakage_components(ok_records)
    rng = random.Random(seed)  # nosec B311 - muestreo reproducible de splits, no criptográfico
    rng.shuffle(components)

    n = len(ok_records)
    targets = {
        "test": int(round(n * test_size)),
        "val": int(round(n * val_size)),
    }
    targets["train"] = n - targets["test"] - targets["val"]
    counts = {split: 0 for split in SPLITS}

    assignment = {}
    for component in components:
        # Mayor déficit respecto al objetivo; desempate estable test > val > train.
        order = sorted(SPLITS, key=lambda s: (-(targets[s] - counts[s]), SPLITS.index(s)))
        chosen = order[0]
        for idx in component:
            assignment[idx] = chosen
            ok_records[idx]["split"] = chosen
        counts[chosen] += len(component)

    for i, record in enumerate(ok_records):
        normalized[ok_indices[i]] = record

    validate_no_leakage(normalized)
    support = _support_table(normalized)
    canonical = "\n".join(
        f"{r['image_id']}:{r['split']}"
        for r in sorted(normalized, key=lambda x: (x["image_id"], x["sha256"], x["path"]))
        if r["split"]
    )
    assignment_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    summary = {
        "split_id": assignment_hash[:16],
        "assignment_hash": assignment_hash,
        "seed": seed,
        "test_size": test_size,
        "val_size": val_size,
        "records": n,
        "skipped_non_ok": len(normalized) - n,
        "components": len(components),
        "sizes": dict(counts),
        "support": support,
        "missing_support": _missing_support(support),
    }
    return normalized, summary


def enforce_min_support(support, *, min_test_support=0, min_val_support=0, min_train_support=0):
    """Lanza ``SplitError`` si alguna clase queda por debajo de la política."""
    minimums = {
        "test": min_test_support,
        "val": min_val_support,
        "train": min_train_support,
    }
    violations = []
    for attr, classes in support.items():
        for cls, counts in classes.items():
            for split, minimum in minimums.items():
                if counts.get(split, 0) < minimum:
                    violations.append(f"{attr}:{cls} {split}={counts.get(split, 0)} < {minimum}")
    if violations:
        raise SplitError("Soporte insuficiente por clase: " + "; ".join(violations))


def write_split_summary(manifest_path, summary):
    summary_path = manifest_path + ".split.json"
    tmp_path = summary_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, summary_path)
    return summary_path


def apply_splits_to_manifest(
    manifest_path,
    output_path=None,
    *,
    seed=42,
    test_size=0.15,
    val_size=0.15,
    min_test_support=0,
    min_val_support=0,
    min_train_support=0,
):
    output_path = output_path or manifest_path
    records = read_manifest(manifest_path)
    updated, summary = assign_splits(records, seed=seed, test_size=test_size, val_size=val_size)
    enforce_min_support(
        summary["support"],
        min_test_support=min_test_support,
        min_val_support=min_val_support,
        min_train_support=min_train_support,
    )
    write_manifest(output_path, updated)
    summary_path = write_split_summary(output_path, summary)
    summary["manifest"] = output_path
    summary["summary_path"] = summary_path
    return summary
