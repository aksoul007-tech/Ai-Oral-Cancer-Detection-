"""Tests for Phase 6 MLOps lifecycle and Phase 7 operational/prediction monitoring."""

from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT / "mlops"))

import app as backend_app  # noqa: E402
import model_lifecycle as ml  # noqa: E402


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (32, 32), color=(140, 50, 50)).save(buf, format="PNG")
    return buf.getvalue()


def test_evaluate_ground_truth_and_empty_guard():
    """Ground-truth evaluation computes real precision/recall/F1 and rejects empty records."""
    with pytest.raises(ValueError, match="without ground-truth"):
        ml.evaluate_ground_truth([])

    records = [
        {"true_label": "Cancer", "predicted_label": "Cancer"},
        {"true_label": "Cancer", "predicted_label": "Cancer"},
        {"true_label": "Leukoplakia", "predicted_label": "Leukoplakia"},
        {"true_label": "Non-Cancer", "predicted_label": "Leukoplakia"},
    ]
    report = ml.evaluate_ground_truth(records)
    assert report["status"] == "evaluated"
    assert report["sample_count"] == 4
    assert report["accuracy"] == 0.75
    assert report["per_class"]["Cancer"]["recall"] == 1.0
    assert report["per_class"]["Non-Cancer"]["recall"] == 0.0
    assert report["confusion_matrix"]["Non-Cancer"]["Leukoplakia"] == 1


def test_model_version_comparison_and_deployment_history(tmp_path: Path):
    """Comparison gates reject missing/regressing models and record promotions."""
    reg = ml.load_registry(tmp_path / "registry.json")
    ml.register_model_version(
        reg,
        model_id="oral-cancer/1",
        version="1",
        classes=["Cancer", "Leukoplakia", "Non-Cancer"],
        dataset_version="v1",
        stage="production",
        evaluation_metrics=ml.evaluate_ground_truth(
            [
                {"true_label": "Cancer", "predicted_label": "Cancer"},
                {"true_label": "Cancer", "predicted_label": "Non-Cancer"},
                {"true_label": "Non-Cancer", "predicted_label": "Non-Cancer"},
                {"true_label": "Leukoplakia", "predicted_label": "Leukoplakia"},
            ]
        ),
    )
    ml.register_model_version(
        reg,
        model_id="oral-cancer/2",
        version="2",
        classes=["Cancer", "Leukoplakia", "Non-Cancer"],
        dataset_version="v2",
        stage="candidate",
    )

    blocked_missing = ml.compare_model_versions(reg, candidate_version="2", baseline_version="1")
    assert blocked_missing["promote_recommended"] is False

    # Add evaluated metrics where v2 improves Cancer recall (1.0 vs 0.5) and accuracy (1.0 vs 0.75)
    ml.register_model_version(
        reg,
        model_id="oral-cancer/2",
        version="2",
        classes=["Cancer", "Leukoplakia", "Non-Cancer"],
        dataset_version="v2",
        stage="candidate",
        evaluation_metrics=ml.evaluate_ground_truth(
            [
                {"true_label": "Cancer", "predicted_label": "Cancer"},
                {"true_label": "Cancer", "predicted_label": "Cancer"},
                {"true_label": "Non-Cancer", "predicted_label": "Non-Cancer"},
                {"true_label": "Leukoplakia", "predicted_label": "Leukoplakia"},
            ]
        ),
    )
    approved = ml.compare_model_versions(
        reg, candidate_version="2", baseline_version="1", watched_class="Cancer"
    )
    assert approved["promote_recommended"] is True
    assert approved["deltas"]["accuracy"] == 0.25
    assert approved["deltas"]["Cancer_recall"] == 0.5

    dep = ml.record_deployment(
        reg, model_version="2", environment="production", deployed_by="ci-gate", notes="Promoted v2"
    )
    assert dep["model_version"] == "2"
    stages = {m["version"]: m["stage"] for m in reg["models"]}
    assert stages == {"1": "archived", "2": "production"}


def test_monitoring_metrics_and_privacy_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Monitoring tracks counts/latency/distributions and never logs filenames or API keys."""
    log_file = tmp_path / "predictions.jsonl"
    secret_key = "rf-private-monitoring-test-key"
    patient_filename = "patient_john_doe_case_99.png"

    monkeypatch.setenv("ROBOFLOW_API_KEY", secret_key)
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "oral-cancer/3")
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log_file))

    client = backend_app.create_app().test_client()

    # 1 health check
    assert client.get("/health").status_code == 200
    # 1 client error (missing file)
    assert client.post("/predict").status_code == 400

    # 2 successful mocked predictions
    responses = [
        {"top": "Cancer", "confidence": 0.93},
        {"top": "Leukoplakia", "confidence": 0.68},
    ]
    for payload in responses:
        mock_resp = Mock()
        mock_resp.raise_for_status = Mock()
        mock_resp.json = Mock(return_value=payload)
        with patch.object(backend_app.requests, "post", return_value=mock_resp):
            r = client.post(
                "/predict",
                data={"file": (BytesIO(_png_bytes()), patient_filename)},
                content_type="multipart/form-data",
            )
            assert r.status_code == 200

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    snap = metrics_resp.get_json()

    assert snap["requests"]["health_requests_total"] == 1
    assert snap["requests"]["predict_requests_total"] == 3
    assert snap["requests"]["predict_success_total"] == 2
    assert snap["requests"]["predict_client_errors_total"] == 1
    assert snap["requests"]["error_rate_percent"] == 33.33
    assert snap["prediction_distribution"] == {"Cancer": 1, "Leukoplakia": 1}
    assert snap["confidence_distribution"]["buckets_percent"]["90-100"] == 1
    assert snap["confidence_distribution"]["buckets_percent"]["50-75"] == 1
    assert snap["requests_by_model_version"] == {"3": 2}
    assert snap["latency_ms"]["p95"] >= snap["latency_ms"]["min"]

    prom_resp = client.get("/metrics/prometheus")
    assert prom_resp.status_code == 200
    prom_text = prom_resp.get_data(as_text=True)
    assert "oral_ai_predict_requests_total 3" in prom_text

    # Privacy checks: no patient filename or API key in metrics or prediction log
    log_text = log_file.read_text(encoding="utf-8")
    assert patient_filename not in log_text
    assert secret_key not in log_text
    assert patient_filename not in metrics_resp.get_data(as_text=True)
    assert secret_key not in metrics_resp.get_data(as_text=True)
    assert len([json.loads(line) for line in log_text.strip().splitlines()]) == 3
