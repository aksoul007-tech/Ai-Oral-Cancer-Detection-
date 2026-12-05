"""Application and API integration tests (frontend contract -> Flask -> mocked Roboflow)."""

from io import BytesIO
from pathlib import Path
import re
import sys
from unittest.mock import Mock, patch

from PIL import Image
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

import app as backend_app  # noqa: E402


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (48, 48)) -> bytes:
    """Create valid in-memory image bytes for tests."""
    buf = BytesIO()
    Image.new("RGB", size, color=(150, 60, 60)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    """Create a Flask test client with clean Roboflow environment defaults."""
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.delenv("ROBOFLOW_MODEL_ID", raising=False)
    monkeypatch.delenv("ROBOFLOW_MODEL_VERSION", raising=False)
    monkeypatch.setenv("CORS_ORIGINS", "*")
    flask_app = backend_app.create_app()
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def test_frontend_contract_medical_safety_and_no_exposed_keys():
    """Verify frontend upload contract, live API URL, medical safety rules, and no secret keys."""
    html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    js = (REPO_ROOT / "script.js").read_text(encoding="utf-8")

    for element_id in ("imageInput", "checkBtn", "preview", "result", "suggestions", "statusMessage"):
        assert f'id="{element_id}"' in html

    # Preserve existing live Render endpoint
    assert 'https://oral-cancer-ai-0g8i.onrender.com/predict' in js
    assert 'formData.append("file", file)' in js
    assert "data.label" in js
    assert "data.confidence" in js
    assert "res.ok" in js

    # Medical safety & Leukoplakia requirements
    assert "medicalDisclaimer" in html
    assert "research and educational awareness" in html.lower()
    assert "not a medical diagnosis" in html.lower()
    assert "Potentially Malignant Disorder Detected (Leukoplakia)" in js
    assert "risk-moderate" in js
    assert "Low Risk" not in js
    assert "not the probability that a patient has or does not have cancer" in js
    assert "does not prove that cancer is absent" in js

    # XSS safety: avoid innerHTML template interpolation for API data
    assert "innerHTML" not in js
    assert "textContent" in js

    # Ensure no Roboflow private API keys appear in client-side code
    combined = html + "\n" + js
    assert "ROBOFLOW_API_KEY" not in combined
    assert not re.search(r"api_key\s*=", combined, re.IGNORECASE)


def test_root_index_lists_endpoints(client):
    """GET / returns service metadata and lists available endpoints."""
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["service"] == "oral-cancer-ai-backend"
    assert data["status"] == "ok"
    assert data["endpoints"]["health"] == "/health"
    assert data["endpoints"]["predict"] == "/predict"
    assert data["endpoints"]["metrics"] == "/metrics"


def test_backend_security_headers(client):
    """Verify baseline security and no-store cache headers are applied."""
    health_resp = client.get("/health")
    assert health_resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert health_resp.headers.get("X-Frame-Options") == "DENY"

    predict_resp = client.post("/predict")
    assert predict_resp.headers.get("Cache-Control") == "no-store"
    assert predict_resp.headers.get("X-Content-Type-Options") == "nosniff"


def test_health_unconfigured(client):
    """GET /health returns ok and reports roboflow_configured=False without leaking secrets."""
    resp = client.get("/health", headers={"Origin": "http://localhost:8080"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data == {
        "status": "ok",
        "service": "oral-cancer-ai-backend",
        "roboflow_configured": False,
        "model_id": "unconfigured",
        "model_version": "unconfigured",
    }
    assert resp.headers.get("Access-Control-Allow-Origin") in {"*", "http://localhost:8080"}


def test_health_configured_hides_api_key(client, monkeypatch: pytest.MonkeyPatch):
    """GET /health reflects configured state without exposing ROBOFLOW_API_KEY."""
    secret = "super-secret-roboflow-key"
    monkeypatch.setenv("ROBOFLOW_API_KEY", secret)
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "oral-cancer-cls/3")

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["roboflow_configured"] is True
    assert data["model_id"] == "oral-cancer-cls/3"
    assert data["model_version"] == "3"
    assert secret not in resp.get_data(as_text=True)


def test_predict_missing_file_returns_400(client):
    """POST /predict without a 'file' field returns 400."""
    resp = client.post("/predict")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_empty_filename_returns_400(client):
    """POST /predict with empty filename returns 400."""
    resp = client.post(
        "/predict",
        data={"file": (BytesIO(b""), "")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_corrupted_image_returns_400(client):
    """POST /predict rejects non-image payloads."""
    resp = client.post(
        "/predict",
        data={"file": (BytesIO(b"not-a-valid-image"), "corrupt.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "Invalid or corrupted image" in resp.get_json()["error"]


def test_predict_unsupported_format_returns_400(client):
    """POST /predict rejects unsupported image formats like GIF."""
    gif_bytes = _make_image_bytes(fmt="GIF")
    resp = client.post(
        "/predict",
        data={"file": (BytesIO(gif_bytes), "anim.gif")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "Unsupported image format" in resp.get_json()["error"]


def test_predict_unconfigured_returns_503(client):
    """POST /predict returns 503 when Roboflow env vars are missing."""
    png_bytes = _make_image_bytes(fmt="PNG")
    resp = client.post(
        "/predict",
        data={"file": (BytesIO(png_bytes), "oral.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 503
    assert "not configured" in resp.get_json()["error"]


@pytest.mark.parametrize(
    ("rf_payload", "expected_label", "expected_conf"),
    [
        ({"top": "Cancer", "confidence": 0.9412}, "Cancer", 94.12),
        ({"predictions": [{"class": "Non-Cancer", "confidence": 0.88}]}, "Non-Cancer", 88.0),
        (
            {"predictions": {"Leukoplakia": {"confidence": 0.765}, "Normal": {"confidence": 0.2}}},
            "Leukoplakia",
            76.5,
        ),
    ],
)
def test_predict_integration_mocked_roboflow(
    client,
    monkeypatch: pytest.MonkeyPatch,
    rf_payload: dict,
    expected_label: str,
    expected_conf: float,
):
    """Verify full frontend FormData -> Flask -> mocked Roboflow -> JSON response contract."""
    secret = "rf-test-secret-key"
    monkeypatch.setenv("ROBOFLOW_API_KEY", secret)
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "oral-cancer-cls/2")

    mock_resp = Mock()
    mock_resp.raise_for_status = Mock()
    mock_resp.json = Mock(return_value=rf_payload)

    png_bytes = _make_image_bytes(fmt="JPEG")
    with patch.object(backend_app.requests, "post", return_value=mock_resp) as mocked_post:
        resp = client.post(
            "/predict",
            data={"file": (BytesIO(png_bytes), "lesion.jpg")},
            content_type="multipart/form-data",
            headers={"Origin": "https://aksoul007-tech.github.io"},
        )

    assert resp.status_code == 200
    body = resp.get_json()
    assert body == {
        "label": expected_label,
        "confidence": expected_conf,
        "model_version": "2",
    }
    assert secret not in resp.get_data(as_text=True)
    assert resp.headers.get("Access-Control-Allow-Origin") in {
        "*",
        "https://aksoul007-tech.github.io",
    }
    mocked_post.assert_called_once()
    call_kwargs = mocked_post.call_args.kwargs
    assert call_kwargs["params"] == {"api_key": secret}
    assert "file" in call_kwargs["files"]


def test_predict_upstream_timeout_returns_504_without_key_leak(
    client, monkeypatch: pytest.MonkeyPatch
):
    """Upstream timeouts return 504 without exposing API credentials."""
    secret = "rf-secret-never-leak"
    monkeypatch.setenv("ROBOFLOW_API_KEY", secret)
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "oral-cancer-cls/2")

    with patch.object(
        backend_app.requests,
        "post",
        side_effect=requests.Timeout(f"timeout calling https://classify.roboflow.com?api_key={secret}"),
    ):
        resp = client.post(
            "/predict",
            data={"file": (BytesIO(_make_image_bytes()), "lesion.png")},
            content_type="multipart/form-data",
        )

    assert resp.status_code == 504
    assert secret not in resp.get_data(as_text=True)


def test_predict_upstream_http_error_returns_502_without_key_leak(
    client, monkeypatch: pytest.MonkeyPatch
):
    """Upstream HTTP errors return 502 without exposing API credentials."""
    secret = "rf-secret-never-leak"
    monkeypatch.setenv("ROBOFLOW_API_KEY", secret)
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "oral-cancer-cls/2")

    err_resp = Mock(status_code=500)
    http_err = requests.HTTPError(
        f"500 Server Error for url https://classify.roboflow.com?api_key={secret}",
        response=err_resp,
    )
    with patch.object(backend_app.requests, "post", side_effect=http_err):
        resp = client.post(
            "/predict",
            data={"file": (BytesIO(_make_image_bytes()), "lesion.png")},
            content_type="multipart/form-data",
        )

    assert resp.status_code == 502
    assert secret not in resp.get_data(as_text=True)
