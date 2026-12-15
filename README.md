<div align="center">

# HomePredict Pro

**Intelligent Property Insights. Accurate Price Predictions.**

End-to-end residential real estate valuation system built on the Ames Housing Dataset with scikit-learn, FastAPI, Docker, and GitHub Actions.

[Architecture](#architecture) • [Results](#model-performance) • [Quickstart](#quickstart) • [API](#api-endpoints) • [Documentation](#documentation)

</div>

---

## Overview

**HomePredict Pro** (`homepredict-pro`) is a production-oriented machine learning project that predicts residential property sale prices (`SalePrice` in USD). It progresses from foundational Simple and Multiple Linear Regression with full statistical diagnostics to nested cross-validation model selection, `joblib` artifact packaging with SHA-256 verification, a strict FastAPI prediction service, automated testing, and containerization.

---

## Architecture

```mermaid
flowchart LR
    A["Ames Housing<br/>(1,460 x 81)"] --> B["Cleaning &<br/>Preprocessing"]
    B --> C["Feature Engineering<br/>& Log1p"]
    C --> D["Nested CV<br/>Model Selection"]
    D --> E["Packaged Joblib<br/>(SHA-256 Verified)"]
    E --> F["FastAPI Service<br/>& Monitoring"]
    F --> G["Docker &<br/>GitHub Actions CI"]
```

---

## Model Performance

Evaluated on the Ames Housing Dataset (`1,168` training rows / `292` untouched holdout test rows, `random_state=42`):

| Model | Evaluation Split | R² | RMSE (USD) | MAE (USD) |
| :--- | :--- | :---: | :---: | :---: |
| **Simple Linear Regression** (`GrLivArea`) | Holdout Test (`292`) | `0.5543` | `$58,471.76` | — |
| **Multiple Linear Regression** (`16` features) | Holdout Test (`292`) | `0.8591` | `$32,870.00` | — |
| **Selected: `Polynomial_Deg2_Ridge`** (`alpha=10.0`) | Nested 5-Fold CV (`1,168`) | `0.8393 ± 0.0403` | `$30,787.19 ± $4,853.86` | `$18,527.16 ± $196.08` |
| **Selected: `Polynomial_Deg2_Ridge`** (`alpha=10.0`) | Holdout Test (`292`) | **`0.8599`** | **`$32,782.00`** | **`$18,999.98`** |

---

## Quickstart

### 1. Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Run Verification & Tests

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest --cov=src/homepredict -v
python scripts/verify_model_artifacts.py
```

### 3. Start the Prediction API

```powershell
uvicorn homepredict.api.main:app --reload
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

### 4. Docker (on a Docker-enabled host)

```powershell
docker compose up --build -d
```

---

## API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Service metadata and documentation link |
| `GET` | `/health` | Model load and SHA-256 artifact verification status |
| `GET` | `/api/v1/model/info` | Safe model metadata (algorithm, hyperparameters, features) |
| `POST` | `/api/v1/predict` | Single property `SalePrice` prediction (USD) |
| `POST` | `/api/v1/predict/batch` | Batch prediction (1–100 records, preserves order) |
| `GET` | `/metrics` | Aggregate request, error, and latency metrics |

---

## Project Structure

```text
homepredict-pro/
├── .github/workflows/   # GitHub Actions CI pipeline
├── docs/                # Architecture, model card, API, and planning docs
├── models/              # Packaged joblib pipelines, schema, and SHA-256 checksums
├── reports/             # EDA, CV, diagnostics, and experiment reports/figures
├── scripts/             # Reproducible CLI entry points and verification scripts
├── src/homepredict/     # Modular Python package (api, eda, evaluation, features, models, preprocessing)
├── tests/               # Pytest unit, integration, API, and security tests (33/33 passing)
├── Dockerfile           # Non-root Python 3.13-slim container definition
├── docker-compose.yml   # Local API service with /health check
└── pyproject.toml       # Dependencies, Ruff, and Pytest configuration
```

---

## Documentation

- [Final Project Report](docs/FINAL_PROJECT_REPORT.md) & [Final Verification Report](docs/FINAL_VERIFICATION_REPORT.md)
- [Model Card](docs/MODEL_CARD.md) & [API Documentation](docs/API_DOCUMENTATION.md)
- [Docker & Deployment](docs/DOCKER_AND_DEPLOYMENT.md) & [Testing & Quality](docs/TESTING_AND_QUALITY.md)
- [Dataset & Licensing](docs/DATASET_AND_LICENSING.md)

---

## License & Attribution

- **Software License:** MIT ([LICENSE](LICENSE)) — applies to source code only.
- **Dataset:** Ames Housing (`house_prices` v1, OpenML ID `42165`, Dean De Cock 2011). OpenML lists `licence: NA`; raw and processed datasets are excluded from Git via `.gitignore`.
