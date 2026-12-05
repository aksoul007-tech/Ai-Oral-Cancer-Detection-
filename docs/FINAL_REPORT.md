# Final Project Implementation Report: DevOps, DataOps & MLOps Integration

**Project:** AI-Based Oral Cancer Detection & Awareness Platform (`aksoul007-tech/Ai-Oral-Cancer-Detection-`)  
**Branch:** `feature/mlops-devops` (not merged to `main`; live Render service untouched)  
**Team:** Aryan Chavan, Vaibhavi Kumbhare, Om Swami — MIT Vishwaprayag University  

---

## 1. Executive Summary

DevOps, DataOps, MLOps, containerization, automated testing, CI/CD, and medical-safety hardening have been integrated into the existing Oral Cancer Detection project without rebuilding the frontend from scratch or breaking the live Render endpoint (`https://oral-cancer-ai-0g8i.onrender.com/predict`).

---

## 2. Phase-by-Phase Implementation Summary

### Phase 1 — Project Inspection & Backend Verification
- Inspected `e:\project` (`index.html`, `style.css`, `script.js`, `README.md`) and probed the live Render deployment (`x-render-origin-server: gunicorn`, `access-control-allow-origin: *`, `POST /predict` contract).
- Original Flask backend source code was not publicly accessible on GitHub or `E:\`, so a clean `backend/` service was implemented preserving the exact `/predict` contract.

### Phase 2 — Git & GitHub Workflow
- Created `.gitignore` blocking `.env` secrets, virtual environments, caches, raw/processed datasets, model weights, and logs.
- Organized work onto dedicated feature branch `feature/mlops-devops` with scoped, atomic commits while keeping `main` clean and GitHub Pages paths intact.

### Phase 3 — Docker Containerization (`backend/Dockerfile`, `backend/.dockerignore`)
- Built a non-root (`appuser`) Python 3.11 slim image running Gunicorn WSGI (`$PORT` configurable) with a built-in `/health` container healthcheck.
- Verified image build (`oral-cancer-ai-backend:local`) and HTTP endpoints inside Docker Desktop (`29.10.1`).

### Phase 4 — CI/CD & Integration Testing (`.github/workflows/ci-cd.yml`, `tests/test_api_integration.py`)
- Implemented a 3-stage GitHub Actions pipeline:
  1. **Lint, Secret Check & Tests**: Ruff code checks, tracked-`.env` leak check, and `pytest` coverage run.
  2. **Docker Build & Smoke Test**: Builds the container and probes `/health` (`200`) and `/predict` (`400` on missing file)—blocked if Stage 1 fails.
  3. **Gated Render Deploy**: Runs only on `main` pushes when `vars.ENABLE_RENDER_DEPLOY == 'true'` and `secrets.RENDER_DEPLOY_HOOK_URL` is configured (masked automatically).

### Phase 5 — DataOps (`dataops/`)
- Built read-only `dataops/validate_dataset.py` supporting Roboflow split (`train/valid/test`) and flat layouts without modifying original dataset files.
- Validates image readability via Pillow, detects within-split duplicates and cross-split data leakage via SHA-256, checks expected vs. discovered classes, reports class imbalance, generates deterministic `dataset_fingerprint_sha256` manifests, and records dataset version history.

### Phase 6 — MLOps Lifecycle (`mlops/`)
- Built `mlops/model_lifecycle.py` and `mlops/model_registry.example.json` to integrate with Roboflow Hosted Inference without rebuilding training infrastructure or claiming automated retraining.
- Supports ground-truth evaluation (`accuracy`, macro precision/recall/F1, per-class metrics, confusion matrix), candidate-vs-baseline promotion gates (`compare_model_versions()`), and deployment audit records (`record_deployment()`).

### Phase 7 — Operational & Prediction Monitoring (`backend/monitoring.py`)
- Added `GET /metrics` (JSON) and `GET /metrics/prometheus` tracking uptime, `/health` and `/predict` request counts, `4xx`/`5xx` error rates, `avg`/`min`/`max`/`p95` latency, predicted label distribution, confidence buckets, and active `model_version`.
- Enforced privacy isolation: no patient images, uploaded filenames, IPs, or API keys are stored or logged.
- Separated operational monitoring (`/metrics`) from genuine clinical accuracy evaluation (which requires verified ground-truth labels).

### Phase 8 — Security Hardening, Medical Safety & Documentation
- **Frontend (`index.html`, `style.css`, `script.js`)**:
  - Preserved live Render endpoint (`https://oral-cancer-ai-0g8i.onrender.com/predict`).
  - Added client-side format (`JPG`, `PNG`, `WEBP`, `BMP`) and `10 MB` size validation, loading state, `res.ok` + JSON validation, and XSS-safe DOM rendering (`textContent`).
  - Fixed `LEUKOPLAKIA` risk handling into its own **Potentially Malignant Disorder** tier (never labeled low risk or harmless) and fixed `"NON-CANCER"` substring matching.
  - Added explicit **Medical & Research Disclaimer** and clarified that model confidence is pattern similarity—not patient cancer probability—and benign predictions never prove cancer is absent.
- **Backend (`backend/app.py`)**:
  - Sanitized forwarded filenames via `secure_filename` and added `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/predict` and `/metrics`.

---

## 3. Verification Matrix (Completed vs. Pending / Unverified)

| Check / Capability | Status | Scope & Notes |
| :--- | :--- | :--- |
| Ruff lint (`backend`, `dataops`, `mlops`, `tests`) | **Passed** | `All checks passed!` after Phase 8 edits |
| Automated `pytest` suite (`tests/`) | **Passed** | `20 passed in 1.09s` (Roboflow HTTP calls mocked) |
| Docker build & `/health`, `/metrics`, `/predict` smoke checks | **Passed** | Verified locally in Docker Desktop (`29.10.1`) with mock/unconfigured states |
| Live Roboflow Hosted Inference (`classify.roboflow.com`) | **Unverified** | Requires real `ROBOFLOW_API_KEY` and `ROBOFLOW_MODEL_ID` at runtime |
| Real exported Roboflow dataset validation | **Unverified** | Validated on synthetic datasets; awaiting local dataset export path |
| GitHub Actions CI run on GitHub & merge to `main` | **Pending** | Changes remain on local `feature/mlops-devops` awaiting push/PR confirmation |
