"""MLOps lifecycle utilities: Roboflow model metadata, ground-truth evaluation, comparison, and deployment tracking."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def load_registry(registry_path: Path) -> dict[str, Any]:
    """Load an existing model registry JSON file or initialize an empty structure."""
    if not registry_path.exists():
        return {"schema_version": "1.0", "models": [], "deployments": []}
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    data.setdefault("schema_version", "1.0")
    data.setdefault("models", [])
    data.setdefault("deployments", [])
    return data


def save_registry(registry_path: Path, registry: dict[str, Any]) -> None:
    """Persist the model registry JSON cleanly."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def register_model_version(
    registry: dict[str, Any],
    *,
    model_id: str,
    version: str,
    classes: list[str],
    dataset_version: str = "unlinked",
    dataset_fingerprint_sha256: str = "",
    stage: str = "candidate",
    evaluation_metrics: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Register or update a Roboflow Hosted model version in the metadata registry."""
    entry = {
        "model_id": model_id,
        "version": str(version),
        "serving_platform": "Roboflow Hosted Inference API",
        "classes": list(classes),
        "dataset_version": dataset_version,
        "dataset_fingerprint_sha256": dataset_fingerprint_sha256,
        "stage": stage,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_metrics": evaluation_metrics
        if evaluation_metrics is not None
        else {"status": "pending_actual_evaluation"},
        "notes": notes,
    }
    models = [m for m in registry["models"] if str(m.get("version")) != str(version)]
    models.append(entry)
    registry["models"] = models
    return entry


def evaluate_ground_truth(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute real classification metrics from labeled ground-truth prediction records."""
    if not records:
        raise ValueError("Cannot evaluate model performance without ground-truth labeled records.")

    labels_set: set[str] = set()
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    correct = 0

    for row in records:
        true_label = str(row.get("true_label", "")).strip()
        pred_label = str(row.get("predicted_label", "")).strip()
        if not true_label or not pred_label:
            raise ValueError("Each record must include non-empty 'true_label' and 'predicted_label'.")
        labels_set.update([true_label, pred_label])
        confusion[true_label][pred_label] += 1
        if true_label == pred_label:
            correct += 1

    sorted_labels = sorted(labels_set)
    total = len(records)
    accuracy = round(correct / total, 4)

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for cls in sorted_labels:
        tp = confusion[cls][cls]
        fp = sum(confusion[other][cls] for other in sorted_labels if other != cls)
        fn = sum(confusion[cls][other] for other in sorted_labels if other != cls)
        support = sum(confusion[cls].values())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[cls] = {
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
        }
        if support > 0:
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

    macro_precision = round(sum(precisions) / len(precisions), 4) if precisions else 0.0
    macro_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
    macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0

    matrix = {
        true_cls: {pred_cls: confusion[true_cls][pred_cls] for pred_cls in sorted_labels}
        for true_cls in sorted_labels
    }

    return {
        "status": "evaluated",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": total,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def _find_model(registry: dict[str, Any], version: str) -> dict[str, Any]:
    for entry in registry.get("models", []):
        if str(entry.get("version")) == str(version):
            return entry
    raise KeyError(f"Model version '{version}' not found in registry.")


def compare_model_versions(
    registry: dict[str, Any],
    *,
    candidate_version: str,
    baseline_version: str,
    min_accuracy_delta: float = 0.0,
    min_macro_f1_delta: float = 0.0,
    watched_class: str | None = None,
    min_watched_recall_delta: float = 0.0,
) -> dict[str, Any]:
    """Compare candidate vs baseline model evaluation metrics and evaluate promotion gate."""
    candidate = _find_model(registry, candidate_version)
    baseline = _find_model(registry, baseline_version)

    cand_m = candidate.get("evaluation_metrics") or {}
    base_m = baseline.get("evaluation_metrics") or {}

    if cand_m.get("status") != "evaluated" or base_m.get("status") != "evaluated":
        return {
            "candidate_version": candidate_version,
            "baseline_version": baseline_version,
            "promote_recommended": False,
            "reasons": [
                "Actual evaluation metrics are missing for candidate or baseline version."
            ],
        }

    acc_delta = round(float(cand_m["accuracy"]) - float(base_m["accuracy"]), 4)
    f1_delta = round(float(cand_m["macro_f1"]) - float(base_m["macro_f1"]), 4)
    recall_delta = round(float(cand_m["macro_recall"]) - float(base_m["macro_recall"]), 4)

    reasons: list[str] = []
    promote = True

    if acc_delta < min_accuracy_delta:
        promote = False
        reasons.append(f"Accuracy delta {acc_delta:+.4f} is below required {min_accuracy_delta:+.4f}.")
    if f1_delta < min_macro_f1_delta:
        promote = False
        reasons.append(f"Macro-F1 delta {f1_delta:+.4f} is below required {min_macro_f1_delta:+.4f}.")

    watched_delta = None
    if watched_class:
        cand_cls = (cand_m.get("per_class") or {}).get(watched_class, {})
        base_cls = (base_m.get("per_class") or {}).get(watched_class, {})
        if "recall" in cand_cls and "recall" in base_cls:
            watched_delta = round(float(cand_cls["recall"]) - float(base_cls["recall"]), 4)
            if watched_delta < min_watched_recall_delta:
                promote = False
                reasons.append(
                    f"Class '{watched_class}' recall delta {watched_delta:+.4f} "
                    f"is below required {min_watched_recall_delta:+.4f}."
                )
        else:
            promote = False
            reasons.append(f"Watched class '{watched_class}' missing from evaluation metrics.")

    if promote:
        reasons.append("Candidate meets or exceeds all comparison promotion gates.")

    return {
        "candidate_version": candidate_version,
        "baseline_version": baseline_version,
        "candidate_metrics": {
            "accuracy": cand_m["accuracy"],
            "macro_f1": cand_m["macro_f1"],
            "macro_recall": cand_m["macro_recall"],
            "sample_count": cand_m.get("sample_count"),
        },
        "baseline_metrics": {
            "accuracy": base_m["accuracy"],
            "macro_f1": base_m["macro_f1"],
            "macro_recall": base_m["macro_recall"],
            "sample_count": base_m.get("sample_count"),
        },
        "deltas": {
            "accuracy": acc_delta,
            "macro_f1": f1_delta,
            "macro_recall": recall_delta,
            **({f"{watched_class}_recall": watched_delta} if watched_delta is not None else {}),
        },
        "promote_recommended": promote,
        "reasons": reasons,
    }


def record_deployment(
    registry: dict[str, Any],
    *,
    model_version: str,
    environment: str,
    deployed_by: str,
    notes: str = "",
) -> dict[str, Any]:
    """Append a deployment audit record and update model stage if deploying to production."""
    model = _find_model(registry, model_version)
    if environment == "production":
        for entry in registry["models"]:
            if entry.get("stage") == "production" and str(entry.get("version")) != str(model_version):
                entry["stage"] = "archived"
        model["stage"] = "production"

    record = {
        "deployment_id": f"dep-{len(registry['deployments']) + 1:04d}",
        "model_id": model["model_id"],
        "model_version": str(model_version),
        "environment": environment,
        "deployed_by": deployed_by,
        "deployed_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
    }
    registry["deployments"].append(record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="MLOps model lifecycle management CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_p = subparsers.add_parser("evaluate", help="Evaluate labeled prediction JSON records.")
    eval_p.add_argument("--records", required=True, type=Path, help="JSON list of ground-truth records.")

    cmp_p = subparsers.add_parser("compare", help="Compare two model versions in a registry.")
    cmp_p.add_argument("--registry", required=True, type=Path)
    cmp_p.add_argument("--candidate", required=True)
    cmp_p.add_argument("--baseline", required=True)
    cmp_p.add_argument("--watched-class", default=None)

    args = parser.parse_args()

    if args.command == "evaluate":
        records = json.loads(args.records.read_text(encoding="utf-8"))
        print(json.dumps(evaluate_ground_truth(records), indent=2))
        return 0

    if args.command == "compare":
        reg = load_registry(args.registry)
        report = compare_model_versions(
            reg,
            candidate_version=args.candidate,
            baseline_version=args.baseline,
            watched_class=args.watched_class,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["promote_recommended"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
