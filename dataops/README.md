# DataOps: Dataset Validation & Version Tracking

This workflow validates an exported image-classification dataset **without modifying, moving, or deleting any original dataset files**.

## Supported Folder Layouts

1. **Split Layout (standard Roboflow classification folder export)**:
   ```text
   datasets/oral_v1/
     train/
       Cancer/
       Leukoplakia/
       Non-Cancer/
     valid/
       ...
     test/
       ...
   ```
2. **Flat Layout**:
   ```text
   datasets/oral_v1/
     Cancer/
     Leukoplakia/
     Non-Cancer/
   ```

## Checks Performed
- **Image Integrity**: Verifies non-zero size, allowed extensions (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), and readable pixels via Pillow `verify()`.
- **Duplicate & Leakage Detection**: Hashes every valid image with SHA-256 to detect duplicates within a split and **data leakage across splits** (e.g., identical image in `train` and `test`).
- **Class Distribution**: Reports counts and percentages overall and per split, plus class imbalance ratio.
- **Missing / Unexpected Classes**: Compares discovered class folders against `--expected-classes` or `--config`.
- **Dataset Manifest & Version Tracking**: Computes a deterministic `dataset_fingerprint_sha256` across all `(relative_path, sha256)` entries and records metadata in a JSON version registry (`dataset_versions.json`) without tracking raw images in Git.

## Running Locally (Windows PowerShell)

```powershell
e:\project\.venv\Scripts\python.exe e:\project\dataops\validate_dataset.py `
  --dataset-dir "path\to\exported-dataset" `
  --version "v1" `
  --expected-classes "Cancer,Leukoplakia,Non-Cancer" `
  --manifest-out e:\project\dataops\manifests\v1_manifest.json `
  --registry-out e:\project\dataops\dataset_versions.json `
  --notes "Initial Roboflow classification export check"
```
