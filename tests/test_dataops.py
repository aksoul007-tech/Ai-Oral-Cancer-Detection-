"""Automated tests for the read-only DataOps validation and manifest workflow."""

from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "dataops"))

import validate_dataset as vd  # noqa: E402


def _save_sample_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())


def test_clean_split_dataset_passes_and_tracks_versions(tmp_path: Path):
    """Valid split dataset generates deterministic fingerprint and version registry entry."""
    ds = tmp_path / "dataset"
    _save_sample_image(ds / "train" / "Cancer" / "img1.png", (200, 10, 10))
    _save_sample_image(ds / "train" / "Non-Cancer" / "img2.png", (10, 200, 10))
    _save_sample_image(ds / "valid" / "Cancer" / "img3.png", (210, 20, 20))
    _save_sample_image(ds / "test" / "Non-Cancer" / "img4.png", (20, 210, 20))

    manifest_a = vd.validate_dataset(
        ds, expected_classes=["Cancer", "Non-Cancer"], dataset_version="v1"
    )
    manifest_b = vd.validate_dataset(
        ds, expected_classes=["Cancer", "Non-Cancer"], dataset_version="v1"
    )

    assert manifest_a["summary"]["validation_passed"] is True
    assert manifest_a["layout"] == "split"
    assert manifest_a["summary"]["total_valid_images"] == 4
    assert manifest_a["summary"]["corrupt_or_unreadable_count"] == 0
    assert manifest_a["summary"]["cross_split_duplicate_groups_count"] == 0
    assert manifest_a["dataset_fingerprint_sha256"] == manifest_b["dataset_fingerprint_sha256"]

    registry_path = tmp_path / "dataset_versions.json"
    versions = vd.update_version_registry(registry_path, manifest_a, notes="synthetic clean check")
    assert len(versions) == 1
    assert json.loads(registry_path.read_text(encoding="utf-8"))["versions"][0]["dataset_version"] == "v1"


def test_detects_corrupt_and_zero_byte_images(tmp_path: Path):
    """Corrupt and zero-byte images fail validation without altering files."""
    ds = tmp_path / "dataset"
    _save_sample_image(ds / "Cancer" / "good.png", (180, 30, 30))
    bad_file = ds / "Cancer" / "corrupt.jpg"
    bad_file.write_bytes(b"not-a-jpeg")
    empty_file = ds / "Non-Cancer" / "empty.png"
    empty_file.parent.mkdir(parents=True, exist_ok=True)
    empty_file.write_bytes(b"")

    manifest = vd.validate_dataset(ds, expected_classes=["Cancer", "Non-Cancer"])
    assert manifest["summary"]["validation_passed"] is False
    assert manifest["summary"]["corrupt_or_unreadable_count"] == 2
    assert bad_file.read_bytes() == b"not-a-jpeg"
    assert empty_file.read_bytes() == b""


def test_detects_cross_split_duplicates_and_class_mismatches(tmp_path: Path):
    """Cross-split duplicate images and missing/unexpected classes fail validation."""
    ds = tmp_path / "dataset"
    _save_sample_image(ds / "train" / "Cancer" / "dup.png", (120, 40, 40))
    # Identical bytes copied into test split -> leakage!
    _save_sample_image(ds / "test" / "Cancer" / "dup_copy.png", (120, 40, 40))
    _save_sample_image(ds / "train" / "UnexpectedClass" / "x.png", (40, 40, 120))

    manifest = vd.validate_dataset(
        ds, expected_classes=["Cancer", "Leukoplakia", "Non-Cancer"]
    )
    assert manifest["summary"]["validation_passed"] is False
    assert manifest["summary"]["duplicate_groups_count"] == 1
    assert manifest["summary"]["cross_split_duplicate_groups_count"] == 1
    assert manifest["summary"]["missing_classes"] == ["Leukoplakia", "Non-Cancer"]
    assert manifest["summary"]["unexpected_classes"] == ["UnexpectedClass"]
