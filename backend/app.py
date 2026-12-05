"""Flask inference backend for AI-Based Oral Cancer Detection."""

from io import BytesIO
import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from monitoring import create_metrics_collector
from PIL import Image, UnidentifiedImageError
import requests
from werkzeug.utils import secure_filename

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("oral_cancer_backend")

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
DEFAULT_MAX_IMAGE_MB = 10


def _get_max_image_bytes() -> int:
    """Return the configured maximum upload size in bytes."""
    raw_mb = os.getenv("MAX_IMAGE_SIZE_MB", str(DEFAULT_MAX_IMAGE_MB))
    try:
        mb = max(1, int(raw_mb))
    except ValueError:
        mb = DEFAULT_MAX_IMAGE_MB
    return mb * 1024 * 1024


def _parse_cors_origins() -> str | list[str]:
    """Parse CORS_ORIGINS env var into a string or list of allowed origins."""
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return "*"
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _extract_model_version(model_id: str) -> str:
    """Return explicit ROBOFLOW_MODEL_VERSION or infer version suffix from model_id."""
    explicit = os.getenv("ROBOFLOW_MODEL_VERSION", "").strip()
    if explicit:
        return explicit
    if "/" in model_id:
        return model_id.rsplit("/", maxsplit=1)[-1] or "unknown"
    return "unconfigured"


def _validate_image_bytes(image_bytes: bytes) -> tuple[bool, str]:
    """Validate non-empty bytes and verify image format in memory without saving."""
    if not image_bytes:
        return False, "Uploaded file is empty."

    max_bytes = _get_max_image_bytes()
    if len(image_bytes) > max_bytes:
        return False, f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img_format = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError):
        return False, "Invalid or corrupted image file."

    if img_format not in ALLOWED_IMAGE_FORMATS:
        allowed = ", ".join(sorted(ALLOWED_IMAGE_FORMATS))
        return False, f"Unsupported image format '{img_format}'. Allowed: {allowed}."

    return True, ""


def _normalize_confidence(raw_conf: Any) -> float:
    """Convert a 0-1 or 0-100 confidence score into a 0-100 percentage."""
    try:
        value = float(raw_conf)
    except (TypeError, ValueError):
        return 0.0
    if 0.0 <= value <= 1.0:
        value *= 100.0
    return round(max(0.0, min(100.0, value)), 2)


def parse_roboflow_response(payload: dict[str, Any]) -> tuple[str, float]:
    """Extract top predicted class label and percentage confidence from Roboflow JSON."""
    if "top" in payload:
        label = str(payload.get("top") or "Unknown")
        return label, _normalize_confidence(payload.get("confidence", 0.0))

    predictions = payload.get("predictions")
    if isinstance(predictions, list) and predictions:
        best = max(predictions, key=lambda item: float(item.get("confidence", 0.0)))
        label = str(best.get("class") or best.get("label") or "Unknown")
        return label, _normalize_confidence(best.get("confidence", 0.0))

    if isinstance(predictions, dict) and predictions:
        best_label, best_info = max(
            predictions.items(),
            key=lambda kv: float(kv[1].get("confidence", 0.0)) if isinstance(kv[1], dict) else 0.0,
        )
        conf = best_info.get("confidence", 0.0) if isinstance(best_info, dict) else 0.0
        return str(best_label), _normalize_confidence(conf)

    return "Unknown", 0.0


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = _get_max_image_bytes()
    metrics = create_metrics_collector()
    app.extensions["metrics"] = metrics

    CORS(
        app,
        resources={
            r"/": {"origins": _parse_cors_origins()},
            r"/predict": {"origins": _parse_cors_origins()},
            r"/health": {"origins": _parse_cors_origins()},
            r"/metrics": {"origins": _parse_cors_origins()},
        },
    )

    @app.get("/")
    def index():
        """Return service metadata and available API endpoints."""
        return (
            jsonify(
                {
                    "service": "oral-cancer-ai-backend",
                    "status": "ok",
                    "endpoints": {
                        "health": "/health",
                        "predict": "/predict",
                        "metrics": "/metrics",
                        "metrics_prometheus": "/metrics/prometheus",
                    },
                }
            ),
            200,
        )

    @app.get("/health")
    def health():
        """Return service health and non-secret model configuration status."""
        metrics.record_health()
        api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
        model_id = os.getenv("ROBOFLOW_MODEL_ID", "").strip()
        configured = bool(api_key and model_id)
        return (
            jsonify(
                {
                    "status": "ok",
                    "service": "oral-cancer-ai-backend",
                    "roboflow_configured": configured,
                    "model_id": model_id if model_id else "unconfigured",
                    "model_version": _extract_model_version(model_id) if model_id else "unconfigured",
                }
            ),
            200,
        )

    @app.get("/metrics")
    def get_metrics():
        """Return operational API metrics and anonymized prediction distribution."""
        model_id = os.getenv("ROBOFLOW_MODEL_ID", "").strip()
        model_version = _extract_model_version(model_id) if model_id else "unconfigured"
        return jsonify(metrics.snapshot(model_id=model_id, model_version=model_version)), 200

    @app.get("/metrics/prometheus")
    def get_metrics_prometheus():
        """Return operational API metrics in Prometheus plain-text format."""
        model_id = os.getenv("ROBOFLOW_MODEL_ID", "").strip()
        model_version = _extract_model_version(model_id) if model_id else "unconfigured"
        body = metrics.to_prometheus(model_id=model_id, model_version=model_version)
        return Response(body, status=200, mimetype="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/predict")
    def predict():
        """Accept an uploaded oral image ('file') and return classification label & confidence."""
        started = time.perf_counter()
        model_id = os.getenv("ROBOFLOW_MODEL_ID", "").strip()
        model_version = _extract_model_version(model_id) if model_id else "unconfigured"

        def _error(message: str, status_code: int):
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            metrics.record_prediction(
                status_code=status_code,
                latency_ms=elapsed_ms,
                model_version=model_version,
            )
            return jsonify({"error": message}), status_code

        if "file" not in request.files:
            return _error("No 'file' field provided in form data.", 400)

        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return _error("No image file selected.", 400)

        image_bytes = uploaded.read()
        is_valid, err_msg = _validate_image_bytes(image_bytes)
        if not is_valid:
            return _error(err_msg, 400)

        api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
        if not api_key or not model_id:
            return _error(
                "Model inference is not configured. "
                "Set ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID environment variables.",
                503,
            )

        base_url = os.getenv("ROBOFLOW_API_URL", "https://classify.roboflow.com").rstrip("/")
        endpoint = f"{base_url}/{model_id.lstrip('/')}"
        timeout_sec = float(os.getenv("ROBOFLOW_TIMEOUT_SECONDS", "15"))

        safe_filename = secure_filename(uploaded.filename) or "upload.jpg"

        try:
            response = requests.post(
                endpoint,
                params={"api_key": api_key},
                files={
                    "file": (
                        safe_filename,
                        image_bytes,
                        uploaded.mimetype or "application/octet-stream",
                    )
                },
                timeout=timeout_sec,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout:
            logger.warning("Roboflow inference timed out for model_id=%s", model_id)
            return _error("Upstream inference service timed out.", 504)
        except requests.RequestException as exc:
            # Never log or return request URL/params containing api_key
            status_code = getattr(exc.response, "status_code", None)
            logger.error("Roboflow inference request failed (status=%s)", status_code)
            return _error("Upstream inference service failed.", 502)
        except ValueError:
            logger.error("Roboflow returned non-JSON response")
            return _error("Invalid response from inference service.", 502)

        label, confidence = parse_roboflow_response(payload)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        metrics.record_prediction(
            status_code=200,
            latency_ms=elapsed_ms,
            model_version=model_version,
            label=label,
            confidence=confidence,
        )
        return (
            jsonify(
                {
                    "label": label,
                    "confidence": confidence,
                    "model_version": model_version,
                }
            ),
            200,
        )

    @app.after_request
    def apply_security_headers(response):
        """Attach baseline security headers and prevent caching of inference/metrics responses."""
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.path in {"/predict", "/metrics", "/metrics/prometheus"}:
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(413)
    def payload_too_large(_error):
        max_mb = _get_max_image_bytes() // (1024 * 1024)
        return jsonify({"error": f"Image exceeds maximum allowed size of {max_mb} MB."}), 413

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
