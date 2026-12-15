# HomePredict Pro

**Intelligent Property Insights. Accurate Price Predictions.**

> **Project Status:** Phases 1–15 **COMPLETE** | Phase 16 **PARTIALLY COMPLETE** (Local Git repository & final documentation ready; GitHub remote push pending authentication).

---

## Overview

HomePredict Pro is an end-to-end, production-oriented machine learning system for predicting residential property sale prices (`SalePrice` in USD) using the **Ames Housing Dataset**. It progresses from Simple and Multiple Linear Regression with full statistical diagnostics to nested cross-validation model selection, `joblib` artifact packaging, FastAPI serving, automated testing, Docker, and GitHub Actions CI.

---

## Architecture

```mermaid
flowchart LR
    A[Ames Housing Raw Data] --> B[Preprocessing & Cleaning]
    B --> C[Feature Engineering & Log1p]
    C --> D[Nested CV Model Selection]
    D --> E[Packaged Joblib + SHA-256]
    E --> F[FastAPI Service + Monitoring]
    F --> G[Docker & GitHub Actions CI]
```

---

## Model Results Summary

| Model | Validation / Split | R² | RMSE (USD) | MAE (USD) |
| :--- | :--- | :---: | :---: | :---: |
| **Simple Linear Regression (`GrLivArea`)** | Holdout Test (292) | `0.5543` | `$58,471.76` | — |
| **Multiple Linear Regression (16 features)** | Holdout Test (292) | `0.8591` | `$32,870.00` | — |
| **Selected: `Polynomial_Deg2_Ridge` (`alpha=10.0`)** | Nested 5-Fold CV (1,168) | `0.8393 ± 0.0403` | `$30,787.19 ± $4,853.86` | `$18,527.16 ± $196.08` |
| **Selected: `Polynomial_Deg2_Ridge` (`alpha=10.0`)** | Holdout Test (292) | `0.8599` | `$32,782.00` | `$18,999.98` |

---

## Quickstart (Windows PowerShell)

1. **Setup Virtual Environment & Dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```
2. **Run Verification & Tests:**
   ```powershell
   python -m ruff check .
   python -m ruff format --check .
   python -m pytest --cov=src/homepredict -v
   python scripts/verify_model_artifacts.py
   ```
3. **Run FastAPI Prediction Service:**
   ```powershell
   uvicorn homepredict.api.main:app --reload
   ```
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - Health: `GET /health` | Info: `GET /api/v1/model/info` | Predict: `POST /api/v1/predict` | Batch: `POST /api/v1/predict/batch` | Metrics: `GET /metrics`
4. **Docker (on a Docker-enabled host):**
   ```powershell
   docker compose up --build -d
   ```

---

## Dataset & Licensing

- **Software License:** MIT ([LICENSE](LICENSE)) — applies to source code only.
- **Dataset:** Ames Housing (`house_prices` v1, OpenML ID `42165`, Dean De Cock 2011). OpenML lists `licence: NA`; raw and processed datasets are excluded from Git via `.gitignore`.
