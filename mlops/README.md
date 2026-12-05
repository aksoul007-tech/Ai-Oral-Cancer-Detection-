# MLOps & Monitoring Integration

## Scope & Roboflow Integration
- Training stays on **Roboflow** (no custom training pipeline is rebuilt, and automated retraining is **not** claimed).
- The Flask backend serves predictions by calling the **Roboflow Hosted Inference API** configured via `ROBOFLOW_API_KEY` and `ROBOFLOW_MODEL_ID`.
- Model promotion between Roboflow versions is controlled via environment variable (`ROBOFLOW_MODEL_ID=<project>/<new_version>`) after passing the comparison gate.

## Phase 6: MLOps Lifecycle ([model_lifecycle.py](model_lifecycle.py))
- **Model Metadata & Version Tracking**: Tracks `model_id`, `version`, linked `dataset_version` & `dataset_fingerprint_sha256`, and `stage` (`candidate`, `production`, `archived`).
- **Ground-Truth Evaluation**: `evaluate_ground_truth()` computes accuracy, macro precision/recall/F1, per-class metrics, and a confusion matrix from clinician-verified labeled predictions.
- **Version Comparison Gate**: `compare_model_versions()` compares candidate vs. baseline versions and blocks promotion if metrics are missing or regress.
- **Deployment History**: `record_deployment()` keeps an audit log of version rollouts across environments.

## Phase 7: Monitoring ([../backend/monitoring.py](../backend/monitoring.py))
- **`GET /health`**: API availability and non-secret Roboflow configuration check.
- **`GET /metrics`**: JSON snapshot of uptime, total/successful/4xx/5xx requests, error rate %, average/min/max/p95 latency, predicted label distribution, confidence histogram (`0-25%` to `90-100%`), and counts by `model_version`.
- **`GET /metrics/prometheus`**: Prometheus scrape endpoint.
- **Privacy**: No patient images, uploaded filenames, IP addresses, or API keys are ever logged or exposed.
- **Operational vs. Accuracy Monitoring**: `/metrics` tracks operational health and prediction distributions. Genuine clinical accuracy can only be measured offline with `evaluate_ground_truth()` once verified ground-truth labels are collected.
