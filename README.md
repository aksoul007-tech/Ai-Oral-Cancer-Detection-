# Oral Cancer Awareness & AI Screening Platform

AI-based Oral Cancer Awareness and Preliminary Image Screening website integrated with **DevOps**, **DataOps**, **MLOps**, **Docker**, and **GitHub Actions CI/CD**.

> **Medical & Research Disclaimer:** This platform is strictly for **research and educational awareness**—it is **not** a medical diagnostic tool. Model classification confidence scores reflect pattern similarity to training images, **not** the probability that a patient has or does not have cancer. A benign or non-cancer prediction never proves cancer is absent, and potentially malignant findings such as **Leukoplakia** require prompt clinical evaluation by a dentist, ENT specialist, or oncologist.

---

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Client["Frontend (GitHub Pages / Local HTTP)"]
        UI["index.html + style.css + script.js\n(Client-side file validation, loading state, XSS-safe DOM)"]
    end

    subgraph Backend["Flask API Service (Render / Docker)"]
        API["backend/app.py (Gunicorn WSGI)\nPOST /predict | GET /health\nGET /metrics | GET /metrics/prometheus"]
        MON["backend/monitoring.py\n(In-memory latency, counts, error rate,\nprediction/confidence distribution; zero PII/images)"]
        API --> MON
    end

    subgraph Roboflow["Roboflow Hosted Platform"]
        RF_API["Roboflow Hosted Classification API\n(ROBOFLOW_API_KEY + ROBOFLOW_MODEL_ID via env)"]
        RF_TRAIN["Roboflow Dataset & Model Versions\n(Unmodified external source of truth)"]
        RF_TRAIN --> RF_API
    end

    subgraph Ops["Engineering & Governance Pipelines"]
        CI[".github/workflows/ci-cd.yml\nRuff Lint -> Secret Check -> Pytest -> Docker Smoke Test -> Gated Render Deploy"]
        DATA["dataops/validate_dataset.py\nRead-only integrity, SHA-256 duplicates, class balance, manifest & version registry"]
        ML["mlops/model_lifecycle.py\nGround-truth eval, version comparison gate, deployment audit log"]
    end

    UI -- "HTTPS POST multipart/form-data ('file')" --> API
    API -- "HTTPS POST + api_key (server-side only)" --> RF_API
    DATA -. "dataset_fingerprint_sha256" .-> ML
    ML -. "Validated ROBOFLOW_MODEL_ID version" .-> API
    CI -. "Gates code & container before deploy" .-> Backend
```

---

## Repository Structure

```text
.
├── .github/workflows/ci-cd.yml       # GitHub Actions lint, test, Docker smoke test & gated deploy
├── .gitignore                        # Excludes .env secrets, venvs, datasets, model weights, logs
├── index.html                        # Oral cancer awareness UI & screening upload card
├── style.css                         # Responsive styles & risk-tier styling
├── script.js                         # Validated upload, live Render API call, safe DOM rendering
├── README.md                         # Project & engineering documentation
├── backend/
│   ├── app.py                        # Flask + Gunicorn API (/predict, /health, /metrics, /metrics/prometheus)
│   ├── monitoring.py                 # Thread-safe operational & anonymized prediction metrics
│   ├── requirements.txt              # Runtime dependencies
│   ├── requirements-dev.txt          # Dev/test dependencies (pytest, pytest-cov, ruff)
│   ├── .env.example                  # Environment variable template (no real secrets)
│   ├── Dockerfile                    # Non-root Python 3.11 container image
│   └── .dockerignore                 # Docker build context exclusions
├── dataops/
│   ├── validate_dataset.py           # Read-only dataset validator, SHA-256 manifest & version registry
│   ├── dataset_config.example.json   # Configurable expected-classes template
│   └── README.md                     # DataOps usage guide
├── mlops/
│   ├── model_lifecycle.py            # Ground-truth evaluation, version comparison gate & deploy history
│   ├── model_registry.example.json   # Roboflow model metadata & deployment audit template
│   └── README.md                     # MLOps & monitoring guide
├── tests/
│   ├── test_api_integration.py       # Frontend contract, Flask API, security headers & mocked Roboflow tests
│   ├── test_dataops.py               # Dataset validation, leakage & manifest tests
│   └── test_mlops_monitoring.py      # MLOps comparison gate, monitoring & privacy isolation tests
└── docs/
    └── FINAL_REPORT.md               # Phase-by-phase DevOps/DataOps/MLOps implementation report
```

---

## Quick Start (Windows PowerShell)

### 1. Local Frontend Preview
```powershell
python -m http.server 8080 --directory e:\project
```
Open `http://localhost:8080`. The frontend sends image uploads to `https://oral-cancer-ai-0g8i.onrender.com/predict`.

### 2. Local Automated Tests & Lint
```powershell
python -m venv e:\project\.venv
e:\project\.venv\Scripts\pip.exe install -r e:\project\backend\requirements-dev.txt
e:\project\.venv\Scripts\ruff.exe check e:\project\backend e:\project\dataops e:\project\mlops e:\project\tests
e:\project\.venv\Scripts\pytest.exe -v e:\project\tests
```

### 3. Docker Container (Flask Backend)
```powershell
docker build -t oral-cancer-ai-backend:local e:\project\backend
docker run --rm -p 5050:5000 `
  -e ROBOFLOW_API_KEY="your_private_roboflow_key" `
  -e ROBOFLOW_MODEL_ID="your-project-slug/version" `
  oral-cancer-ai-backend:local
```
Verify endpoints:
```powershell
Invoke-RestMethod http://localhost:5050/health
Invoke-RestMethod http://localhost:5050/metrics
```

### 4. DataOps Dataset Validation (Read-Only)
See [dataops/README.md](dataops/README.md) for full details:
```powershell
e:\project\.venv\Scripts\python.exe e:\project\dataops\validate_dataset.py `
  --dataset-dir "path\to\exported-dataset" `
  --version "v1" `
  --expected-classes "Cancer,Leukoplakia,Non-Cancer" `
  --manifest-out e:\project\dataops\manifests\v1_manifest.json `
  --registry-out e:\project\dataops\dataset_versions.json
```

### 5. MLOps Lifecycle & Monitoring
See [mlops/README.md](mlops/README.md) for ground-truth evaluation, model version comparison gates, and Prometheus/JSON monitoring details.

---

## Git Branching & Gated Deployment Workflow
- Active engineering branch: `feature/mlops-devops` (all changes are reviewed and tested here before merging to `main`).
- GitHub Actions runs **Ruff lint → Git secret check → Pytest integration/DataOps/MLOps tests → Docker build & smoke test** on every push/PR.
- Automatic Render deployment in `.github/workflows/ci-cd.yml` is **gated off by default** (`vars.ENABLE_RENDER_DEPLOY == 'true'` + `secrets.RENDER_DEPLOY_HOOK_URL`).

---

## Team
- Aryan Chavan
- Vaibhavi Kumbhare
- Om Swami

**MIT Vishwaprayag University**
