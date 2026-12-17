"""Registry local de runs, gates de promoción, model card y rollback."""

import json
import os
from datetime import UTC, datetime

DEFAULT_GATES = {
    "min_macro_f1": {"time": 0.90, "weather": 0.80},
    "min_recall_per_class": 0.70,
    "min_support_per_class": 1,
    "min_coverage": 0.85,
    "min_gain_over_baseline": 0.0,
}

REGISTRY_FILENAME = "registry.json"


class RegistryError(ValueError):
    """Error de registro/rollback."""


class GateError(ValueError):
    """El run no cumple los gates de promoción."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _now():
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_json_atomic(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def load_registry(registry_dir):
    path = os.path.join(registry_dir, REGISTRY_FILENAME)
    if not os.path.exists(path):
        return {"champion": None, "previous": None, "history": []}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("champion", None)
    data.setdefault("previous", None)
    data.setdefault("history", [])
    return data


def save_registry(registry_dir, registry):
    _write_json_atomic(os.path.join(registry_dir, REGISTRY_FILENAME), registry)
    return registry


def merge_gates(gates=None):
    merged = json.loads(json.dumps(DEFAULT_GATES))
    if gates:
        for key, value in gates.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key].update(value)
            else:
                merged[key] = value
    return merged


def check_gates(metrics, gates=None, baseline_metrics=None):
    """Evalúa gates de promoción sobre métricas de test congelado.

    Devuelve un reporte con ``passed`` y ``violations``. No modifica métricas.
    """
    effective = merge_gates(gates)
    violations = []

    for attr in ("time", "weather"):
        attr_metrics = metrics.get(attr)
        if not isinstance(attr_metrics, dict):
            violations.append(f"faltan métricas para '{attr}'")
            continue
        min_f1 = effective["min_macro_f1"].get(attr)
        macro_f1 = float(attr_metrics.get("macro_f1", 0.0))
        if min_f1 is not None and macro_f1 < float(min_f1):
            violations.append(f"{attr} macro_f1={macro_f1:.3f} < {min_f1}")

        min_recall = float(effective.get("min_recall_per_class", 0.0))
        min_support = int(effective.get("min_support_per_class", 0))
        per_class = attr_metrics.get("per_class", {})
        for label, values in per_class.items():
            support = int(values.get("support", 0))
            recall = float(values.get("recall", 0.0))
            if support < min_support:
                violations.append(f"{attr}:{label} support={support} < {min_support}")
            if support > 0 and recall < min_recall:
                violations.append(f"{attr}:{label} recall={recall:.3f} < {min_recall}")

        threshold_metrics = attr_metrics.get("threshold_metrics") or {}
        min_coverage = effective.get("min_coverage")
        if min_coverage is not None and threshold_metrics:
            coverage = float(threshold_metrics.get("coverage", 0.0))
            if coverage < float(min_coverage):
                violations.append(f"{attr} coverage={coverage:.3f} < {min_coverage}")

        if baseline_metrics and attr in baseline_metrics:
            base_f1 = float(baseline_metrics[attr].get("macro_f1", 0.0))
            min_gain = float(effective.get("min_gain_over_baseline", 0.0))
            if macro_f1 <= base_f1 + min_gain:
                violations.append(
                    f"{attr} macro_f1={macro_f1:.3f} no supera baseline={base_f1:.3f}"
                )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "gates": effective,
    }


def run_dir_for(registry_dir, run_id):
    return os.path.join(registry_dir, run_id)


def promote_run(registry_dir, run_id, gates=None, baseline_metrics=None):
    run_dir = run_dir_for(registry_dir, run_id)
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.isdir(run_dir):
        raise RegistryError(f"Run inexistente: {run_dir}")
    if not os.path.isfile(os.path.join(run_dir, "model.keras")):
        raise RegistryError(f"Run sin model.keras: {run_dir}")
    if not os.path.isfile(os.path.join(run_dir, "model.manifest.json")):
        raise RegistryError(f"Run sin model.manifest.json: {run_dir}")
    if not os.path.isfile(metrics_path):
        raise RegistryError(f"Run sin metrics.json: {run_dir}")
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)
    report = check_gates(metrics, gates=gates, baseline_metrics=baseline_metrics)
    if not report["passed"]:
        raise GateError("El run no cumple los gates: " + "; ".join(report["violations"]), report)

    registry = load_registry(registry_dir)
    old_champion = registry.get("champion")
    registry["previous"] = old_champion
    registry["champion"] = run_id
    registry["history"].append(
        {
            "action": "promote",
            "run_id": run_id,
            "previous": old_champion,
            "timestamp": _now(),
            "gates": report["gates"],
        }
    )
    save_registry(registry_dir, registry)
    _write_json_atomic(os.path.join(run_dir, "gate_report.json"), report)
    return registry


def rollback(registry_dir):
    registry = load_registry(registry_dir)
    champion = registry.get("champion")
    previous = registry.get("previous")
    if not champion:
        raise RegistryError("No hay champion para revertir")
    if not previous:
        raise RegistryError("No hay versión previous para rollback")
    registry["champion"] = previous
    registry["previous"] = champion
    registry["history"].append(
        {
            "action": "rollback",
            "from": champion,
            "to": previous,
            "timestamp": _now(),
        }
    )
    save_registry(registry_dir, registry)
    return registry


def _format_metrics_table(metrics):
    lines = ["| Atributo | Clase | Soporte | Precision | Recall | F1 |", "|---|---|---:|---:|---:|---:|"]
    for attr in ("time", "weather"):
        attr_metrics = metrics.get(attr, {})
        for label, values in attr_metrics.get("per_class", {}).items():
            lines.append(
                f"| {attr} | {label} | {values.get('support', 0)} | "
                f"{values.get('precision', 0.0):.3f} | {values.get('recall', 0.0):.3f} | "
                f"{values.get('f1', 0.0):.3f} |"
            )
    return "\n".join(lines)


def write_model_card(
    run_dir,
    manifest,
    metrics=None,
    *,
    config=None,
    baseline_metrics=None,
    gate_report=None,
):
    """Escribe ``model_card.md`` con contrato, métricas, baseline y limitaciones."""
    outputs = {item["name"]: item.get("labels", []) for item in manifest.get("outputs", [])}
    lines = [
        f"# Model Card — {manifest.get('model_version', 'unknown')}",
        "",
        "## Contrato del modelo",
        f"- **Backbone**: `{manifest.get('backbone', 'unknown')}`",
        f"- **Tipo**: `{manifest.get('model_type', 'dual_head')}`",
        f"- **Entrada**: `{manifest.get('input_shape')}` {manifest.get('input_color')} rango {manifest.get('input_range')}",
        f"- **Normalización**: `{manifest.get('normalization')}`",
        f"- **ROI**: `{manifest.get('roi')}`",
        f"- **Salidas**: `{json.dumps(outputs, ensure_ascii=False)}`",
        f"- **Seed**: `{manifest.get('seed')}`",
        f"- **Creado**: `{manifest.get('created_at')}`",
        "",
        "## Configuración de entrenamiento",
        "```json",
        json.dumps(config or {}, indent=2, sort_keys=True, default=str),
        "```",
        "",
    ]

    if metrics:
        lines.extend(
            [
                "## Métricas (test congelado)",
                "",
                "| Atributo | Total | Accuracy | Macro-F1 | Balanced Acc | Brier | ECE | Coverage |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for attr in ("time", "weather"):
            m = metrics.get(attr, {})
            tm = m.get("threshold_metrics", {})
            lines.append(
                f"| {attr} | {m.get('total', 0)} | {m.get('accuracy', 0.0):.3f} | "
                f"{m.get('macro_f1', 0.0):.3f} | {m.get('balanced_accuracy', 0.0):.3f} | "
                f"{m.get('brier', 0.0):.3f} | {m.get('ece', 0.0):.3f} | "
                f"{tm.get('coverage', 0.0):.3f} |"
            )
        joint = metrics.get("joint", {})
        lines.extend(
            [
                "",
                f"- **Exactitud conjunta**: {joint.get('accuracy', 0.0):.3f} "
                f"(soporte {joint.get('support', 0)})",
                "",
                _format_metrics_table(metrics),
                "",
            ]
        )

    if baseline_metrics:
        lines.extend(["## Comparación con baseline", ""])
        for attr in ("time", "weather"):
            if attr in baseline_metrics:
                base = baseline_metrics[attr]
                model_f1 = (metrics or {}).get(attr, {}).get("macro_f1", 0.0)
                lines.append(f"- **{attr}**: modelo macro-F1={model_f1:.3f} vs baseline={base.get('macro_f1', 0.0):.3f}")
        lines.append("")

    if gate_report:
        lines.extend(
            [
                "## Gates de promoción",
                f"- **Resultado**: {'PASS' if gate_report.get('passed') else 'FAIL'}",
            ]
        )
        for violation in gate_report.get("violations", []):
            lines.append(f"- Violación: {violation}")
        lines.append("")

    lines.extend(
        [
            "## Limitaciones",
            "- No es un pronóstico meteorológico ni una medición de irradiancia.",
            "- Noche con infrarrojo, lente tapada o sin cielo visible debe abstenerse (`unknown`).",
            "- Métricas solo representan el split congelado y dominio de cámara evaluados.",
            "",
        ]
    )
    path = os.path.join(run_dir, "model_card.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path
