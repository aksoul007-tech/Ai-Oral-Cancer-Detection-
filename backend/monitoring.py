"""Thread-safe operational and prediction monitoring without storing patient images or PII."""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

CONFIDENCE_BUCKETS = ("0-25", "25-50", "50-75", "75-90", "90-100")


def bucket_confidence(confidence: float) -> str:
    """Map a 0-100 confidence percentage into a monitoring histogram bucket."""
    if confidence < 25.0:
        return "0-25"
    if confidence < 50.0:
        return "25-50"
    if confidence < 75.0:
        return "50-75"
    if confidence < 90.0:
        return "75-90"
    return "90-100"


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile from a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    index = max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1)
    return round(sorted_values[index], 2)


class MetricsCollector:
    """Collects operational API metrics and anonymized prediction statistics."""

    def __init__(self, log_path: str | None = None, max_latency_samples: int = 1000) -> None:
        self._lock = threading.Lock()
        self._started_at_utc = datetime.now(timezone.utc).isoformat()
        self._started_monotonic = time.monotonic()
        self._log_path = Path(log_path) if log_path else None

        self._health_requests = 0
        self._predict_requests = 0
        self._predict_success = 0
        self._predict_client_errors = 0
        self._predict_server_errors = 0

        self._latencies_ms: deque[float] = deque(maxlen=max_latency_samples)
        self._total_latency_ms = 0.0

        self._prediction_counts: Counter[str] = Counter()
        self._model_version_counts: Counter[str] = Counter()
        self._confidence_buckets: Counter[str] = Counter({b: 0 for b in CONFIDENCE_BUCKETS})
        self._confidence_sum = 0.0
        self._confidence_count = 0

    def record_health(self) -> None:
        """Increment health endpoint request counter."""
        with self._lock:
            self._health_requests += 1

    def record_prediction(
        self,
        *,
        status_code: int,
        latency_ms: float,
        model_version: str,
        label: str | None = None,
        confidence: float | None = None,
    ) -> None:
        """Record a prediction request outcome without storing filenames, images, or PII."""
        rounded_latency = round(max(0.0, latency_ms), 2)
        bucket = bucket_confidence(confidence) if confidence is not None else None

        with self._lock:
            self._predict_requests += 1
            self._latencies_ms.append(rounded_latency)
            self._total_latency_ms += rounded_latency

            if 200 <= status_code < 300:
                self._predict_success += 1
                self._model_version_counts[model_version] += 1
                if label is not None:
                    self._prediction_counts[label] += 1
                if confidence is not None and bucket is not None:
                    self._confidence_buckets[bucket] += 1
                    self._confidence_sum += float(confidence)
                    self._confidence_count += 1
            elif 400 <= status_code < 500:
                self._predict_client_errors += 1
            else:
                self._predict_server_errors += 1

        if self._log_path is not None:
            event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "request_id": str(uuid.uuid4()),
                "status_code": status_code,
                "latency_ms": rounded_latency,
                "model_version": model_version,
                "predicted_label": label,
                "confidence": confidence,
                "confidence_bucket": bucket,
            }
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")

    def snapshot(self, *, model_id: str, model_version: str) -> dict[str, Any]:
        """Return a JSON-serializable operational and prediction monitoring snapshot."""
        with self._lock:
            uptime = round(time.monotonic() - self._started_monotonic, 2)
            total_pred = self._predict_requests
            total_errors = self._predict_client_errors + self._predict_server_errors
            error_rate = round((total_errors / total_pred) * 100.0, 2) if total_pred > 0 else 0.0

            samples = sorted(self._latencies_ms)
            avg_latency = (
                round(self._total_latency_ms / total_pred, 2) if total_pred > 0 else 0.0
            )
            min_latency = round(samples[0], 2) if samples else 0.0
            max_latency = round(samples[-1], 2) if samples else 0.0
            p95_latency = _percentile(samples, 95.0)

            avg_confidence = (
                round(self._confidence_sum / self._confidence_count, 2)
                if self._confidence_count > 0
                else 0.0
            )

            return {
                "service": "oral-cancer-ai-backend",
                "started_at_utc": self._started_at_utc,
                "uptime_seconds": uptime,
                "active_model": {
                    "model_id": model_id or "unconfigured",
                    "model_version": model_version or "unconfigured",
                },
                "requests": {
                    "health_requests_total": self._health_requests,
                    "predict_requests_total": total_pred,
                    "predict_success_total": self._predict_success,
                    "predict_client_errors_total": self._predict_client_errors,
                    "predict_server_errors_total": self._predict_server_errors,
                    "error_rate_percent": error_rate,
                },
                "latency_ms": {
                    "avg": avg_latency,
                    "min": min_latency,
                    "max": max_latency,
                    "p95": p95_latency,
                },
                "prediction_distribution": dict(sorted(self._prediction_counts.items())),
                "confidence_distribution": {
                    "buckets_percent": {b: self._confidence_buckets[b] for b in CONFIDENCE_BUCKETS},
                    "avg_confidence_percent": avg_confidence,
                },
                "requests_by_model_version": dict(sorted(self._model_version_counts.items())),
                "monitoring_scope_note": (
                    "Operational metrics only (availability, latency, errors, output distribution). "
                    "True model accuracy requires clinician-verified ground-truth labels."
                ),
            }

    def to_prometheus(self, *, model_id: str, model_version: str) -> str:
        """Render operational metrics in Prometheus text exposition format."""
        snap = self.snapshot(model_id=model_id, model_version=model_version)
        req = snap["requests"]
        lat = snap["latency_ms"]
        lines = [
            "# HELP oral_ai_uptime_seconds Backend process uptime in seconds.",
            "# TYPE oral_ai_uptime_seconds gauge",
            f"oral_ai_uptime_seconds {snap['uptime_seconds']}",
            "# HELP oral_ai_health_requests_total Total /health requests.",
            "# TYPE oral_ai_health_requests_total counter",
            f"oral_ai_health_requests_total {req['health_requests_total']}",
            "# HELP oral_ai_predict_requests_total Total /predict requests.",
            "# TYPE oral_ai_predict_requests_total counter",
            f"oral_ai_predict_requests_total {req['predict_requests_total']}",
            "# HELP oral_ai_predict_success_total Total successful /predict responses.",
            "# TYPE oral_ai_predict_success_total counter",
            f"oral_ai_predict_success_total {req['predict_success_total']}",
            "# HELP oral_ai_predict_errors_total Total failed /predict requests by error class.",
            "# TYPE oral_ai_predict_errors_total counter",
            f'oral_ai_predict_errors_total{{class="4xx"}} {req["predict_client_errors_total"]}',
            f'oral_ai_predict_errors_total{{class="5xx"}} {req["predict_server_errors_total"]}',
            "# HELP oral_ai_predict_latency_ms_avg Average /predict latency in milliseconds.",
            "# TYPE oral_ai_predict_latency_ms_avg gauge",
            f"oral_ai_predict_latency_ms_avg {lat['avg']}",
            "# HELP oral_ai_predict_latency_ms_p95 95th percentile /predict latency in milliseconds.",
            "# TYPE oral_ai_predict_latency_ms_p95 gauge",
            f"oral_ai_predict_latency_ms_p95 {lat['p95']}",
        ]
        for label, count in snap["prediction_distribution"].items():
            safe_label = label.replace('"', '\\"')
            lines.append(f'oral_ai_predictions_by_label_total{{label="{safe_label}"}} {count}')
        for ver, count in snap["requests_by_model_version"].items():
            safe_ver = ver.replace('"', '\\"')
            lines.append(f'oral_ai_predictions_by_model_version_total{{version="{safe_ver}"}} {count}')
        return "\n".join(lines) + "\n"


def create_metrics_collector() -> MetricsCollector:
    """Instantiate MetricsCollector configured via PREDICTION_LOG_PATH env var."""
    log_path = os.getenv("PREDICTION_LOG_PATH", "").strip() or None
    return MetricsCollector(log_path=log_path)
