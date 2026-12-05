"""Read-only DataOps validation, manifest generation, and version tracking for image datasets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train", "valid", "val", "test"}


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_layout(dataset_dir: Path) -> str:
    """Detect whether dataset uses split subdirectories (train/valid/test) or flat class dirs."""
    subdirs = {p.name.lower() for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith(".")}
    return "split" if (subdirs & SPLIT_NAMES) else "flat"


def _iter_dataset_files(dataset_dir: Path, layout: str):
    """Yield (split_name, class_name, file_path) tuples without modifying any files."""
    if layout == "split":
        for split_dir in sorted(dataset_dir.iterdir()):
            if not split_dir.is_dir() or split_dir.name.lower() not in SPLIT_NAMES:
                continue
            split_name = "valid" if split_dir.name.lower() == "val" else split_dir.name.lower()
            for class_dir in sorted(split_dir.iterdir()):
                if not class_dir.is_dir() or class_dir.name.startswith("."):
                    continue
                for file_path in sorted(class_dir.rglob("*")):
                    if file_path.is_file():
                        yield split_name, class_dir.name, file_path
    else:
        for class_dir in sorted(dataset_dir.iterdir()):
            if not class_dir.is_dir() or class_dir.name.startswith("."):
                continue
            for file_path in sorted(class_dir.rglob("*")):
                if file_path.is_file():
                    yield "all", class_dir.name, file_path


def _validate_single_image(file_path: Path) -> tuple[bool, dict[str, Any] | str]:
    """Validate image readability and return metadata dict or error reason."""
    if file_path.stat().st_size == 0:
        return False, "zero-byte file"

    try:
        with Image.open(file_path) as img:
            img_format = (img.format or "").upper()
            width, height = img.size
            img.verify()
        return True, {
            "format": img_format,
            "width": width,
            "height": height,
            "size_bytes": file_path.stat().st_size,
        }
    except (UnidentifiedImageError, OSError) as exc:
        return False, f"unreadable or corrupt image ({exc.__class__.__name__})"


def _compute_dataset_fingerprint(file_records: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 fingerprint across all valid images."""
    hasher = hashlib.sha256()
    for record in sorted(file_records, key=lambda item: item["relative_path"]):
        line = f"{record['relative_path']}:{record['sha256']}\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def _format_distribution(counts: Counter[str], total: int) -> dict[str, dict[str, Any]]:
    """Build class count and percentage mapping."""
    result: dict[str, dict[str, Any]] = {}
    for cls_name in sorted(counts):
        count = counts[cls_name]
        pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        result[cls_name] = {"count": count, "percentage": pct}
    return result


def validate_dataset(
    dataset_dir: Path,
    expected_classes: list[str] | None = None,
    dataset_version: str = "unversioned",
    fail_on_within_split_duplicates: bool = False,
) -> dict[str, Any]:
    """Validate an exported classification dataset directory and return a structured report."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    layout = _detect_layout(dataset_dir)
    valid_records: list[dict[str, Any]] = []
    corrupt_files: list[dict[str, str]] = []
    non_image_files: list[str] = []
    hash_index: dict[str, list[dict[str, str]]] = defaultdict(list)

    overall_counts: Counter[str] = Counter()
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    discovered_classes: set[str] = set()

    for split_name, class_name, file_path in _iter_dataset_files(dataset_dir, layout):
        discovered_classes.add(class_name)
        rel_path = file_path.relative_to(dataset_dir).as_posix()

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            non_image_files.append(rel_path)
            continue

        ok, meta_or_err = _validate_single_image(file_path)
        if not ok:
            corrupt_files.append(
                {
                    "relative_path": rel_path,
                    "split": split_name,
                    "class_name": class_name,
                    "reason": str(meta_or_err),
                }
            )
            continue

        file_hash = _sha256_file(file_path)
        meta = dict(meta_or_err)
        record = {
            "relative_path": rel_path,
            "split": split_name,
            "class_name": class_name,
            "sha256": file_hash,
            **meta,
        }
        valid_records.append(record)
        overall_counts[class_name] += 1
        split_counts[split_name][class_name] += 1
        hash_index[file_hash].append(
            {"relative_path": rel_path, "split": split_name, "class_name": class_name}
        )

    duplicate_groups = [
        {"sha256": digest, "files": items}
        for digest, items in sorted(hash_index.items())
        if len(items) > 1
    ]
    cross_split_duplicates = [
        group
        for group in duplicate_groups
        if len({entry["split"] for entry in group["files"]}) > 1
    ]

    expected_set = set(expected_classes) if expected_classes else set()
    missing_classes = sorted(expected_set - discovered_classes) if expected_set else []
    unexpected_classes = sorted(discovered_classes - expected_set) if expected_set else []

    total_valid = len(valid_records)
    if overall_counts:
        max_c = max(overall_counts.values())
        min_c = min(overall_counts.values())
        imbalance_ratio = round(max_c / min_c, 2) if min_c > 0 else None
    else:
        imbalance_ratio = None

    has_blocking_duplicates = bool(cross_split_duplicates) or (
        fail_on_within_split_duplicates and bool(duplicate_groups)
    )
    validation_passed = (
        total_valid > 0
        and len(corrupt_files) == 0
        and len(missing_classes) == 0
        and len(unexpected_classes) == 0
        and not has_blocking_duplicates
    )

    per_split_dist = {
        split: _format_distribution(counter, sum(counter.values()))
        for split, counter in sorted(split_counts.items())
    }

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "dataset_fingerprint_sha256": _compute_dataset_fingerprint(valid_records),
        "layout": layout,
        "summary": {
            "total_valid_images": total_valid,
            "corrupt_or_unreadable_count": len(corrupt_files),
            "non_image_ignored_count": len(non_image_files),
            "duplicate_groups_count": len(duplicate_groups),
            "cross_split_duplicate_groups_count": len(cross_split_duplicates),
            "discovered_classes": sorted(discovered_classes),
            "missing_classes": missing_classes,
            "unexpected_classes": unexpected_classes,
            "class_imbalance_ratio": imbalance_ratio,
            "validation_passed": validation_passed,
        },
        "class_distribution": {
            "overall": _format_distribution(overall_counts, total_valid),
            "by_split": per_split_dist,
        },
        "issues": {
            "corrupt_files": corrupt_files,
            "non_image_files": non_image_files,
            "duplicate_groups": duplicate_groups,
            "cross_split_duplicates": cross_split_duplicates,
        },
        "files": valid_records,
    }


def update_version_registry(
    registry_path: Path,
    manifest: dict[str, Any],
    notes: str = "",
) -> list[dict[str, Any]]:
    """Record dataset version metadata into a JSON version history file."""
    if registry_path.exists():
        existing = json.loads(registry_path.read_text(encoding="utf-8"))
        versions = existing if isinstance(existing, list) else existing.get("versions", [])
    else:
        versions = []

    entry = {
        "dataset_version": manifest["dataset_version"],
        "dataset_fingerprint_sha256": manifest["dataset_fingerprint_sha256"],
        "recorded_at_utc": manifest["generated_at_utc"],
        "layout": manifest["layout"],
        "total_valid_images": manifest["summary"]["total_valid_images"],
        "discovered_classes": manifest["summary"]["discovered_classes"],
        "validation_passed": manifest["summary"]["validation_passed"],
        "notes": notes,
    }
    versions.append(entry)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps({"versions": versions}, indent=2) + "\n", encoding="utf-8")
    return versions


def _load_expected_classes(raw_classes: str | None, config_path: Path | None) -> list[str] | None:
    """Resolve expected class names from CLI flags or a JSON config file."""
    if raw_classes:
        return [item.strip() for item in raw_classes.split(",") if item.strip()]
    if config_path and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        classes = cfg.get("expected_classes")
        if isinstance(classes, list):
            return [str(c) for c in classes]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only DataOps dataset validation and manifest generator."
    )
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Path to exported dataset.")
    parser.add_argument("--version", default="v1", help="Dataset version label (e.g. v1).")
    parser.add_argument(
        "--expected-classes",
        default=None,
        help="Comma-separated expected class names (e.g. Cancer,Leukoplakia,Non-Cancer).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config file containing expected_classes.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Optional path to write the full manifest JSON.",
    )
    parser.add_argument(
        "--registry-out",
        type=Path,
        default=None,
        help="Optional path to append dataset version tracking entry.",
    )
    parser.add_argument("--notes", default="", help="Optional version registry notes.")
    parser.add_argument(
        "--fail-on-duplicates",
        action="store_true",
        help="Fail validation on within-split duplicates in addition to cross-split duplicates.",
    )
    args = parser.parse_args()

    expected = _load_expected_classes(args.expected_classes, args.config)
    manifest = validate_dataset(
        dataset_dir=args.dataset_dir,
        expected_classes=expected,
        dataset_version=args.version,
        fail_on_within_split_duplicates=args.fail_on_duplicates,
    )

    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.registry_out:
        update_version_registry(args.registry_out, manifest, notes=args.notes)

    compact_report = {k: v for k, v in manifest.items() if k != "files"}
    print(json.dumps(compact_report, indent=2))
    return 0 if manifest["summary"]["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
